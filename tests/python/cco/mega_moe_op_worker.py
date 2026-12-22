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

``--case small`` / ``--case mixed`` (``--net m3`` / ``v4flash``) test the small path (``MegaMoeOp(small=)``,
``op(..., max_tokens=)``): a call on it is checked against the reference with BF16 expert rows
(``rows="bf16"``) at ``SMALL_ROW_TOL`` a row and relL2 ``L2_TOL``; in a call where some rank sends FP8 rows
(the kernel's rule, ``_fp8_senders``; only with ``comb_rows="fp8"``) also against that call's own mix
(``fp8_from=``, ``check(..., bf16_ref=)``), the closer one passing decides, so these cases also accept such a
call against the BF16-row reference. ``--case fp8rows`` sends such calls on purpose and checks them against the
mix only (``--seed``: other weights and inputs).
Where the small path is off (an unsupported node) they print a skip.
``--net k3`` (Kimi K3's routed experts, 112 a rank on 8 ranks) with ``--case edges``: more experts than a
workgroup's threads and the combine at its slot limit.
An op with BF16 combine rows (``comb_rows="bf16"``, the default) is checked against the BF16-row reference on
the big path too, at ``B16_ROW_TOL`` a row (``ROW_TOL`` on ``MAX_TOKENS_NET``) and relL2 ``B16_L2_TOL``.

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
from mori.tensor_utils import from_gpu_ptr

#: DeepSeek V4.1 Flash's MoE layer, with fewer experts to keep the reference small.
NET = dict(
    hidden=5120,
    inter=2304,
    experts=64,
    topk=6,
    swiglu_limit=10.0,
    act="silu",
    swiglu_alpha=1.702,
)
#: DeepSeek V4.1 Flash's MoE layer with its 384 experts (``--net v4flash``): 96 experts a rank on 4 ranks (the
#: big path's two-chunk tables, the small path's EP4 layout), 48 on 8 ranks (the small path's EP8 layout).
NET_V4FLASH = dict(NET, experts=384)
#: MiniMax M3 at EP8 (``--net m3``): the small path's shape.
NET_M3 = dict(
    hidden=6144,
    inter=3072,
    experts=128,
    topk=4,
    swiglu_limit=7.0,
    act="swigluoai",
    swiglu_alpha=1.702,
)
#: Kimi K3's routed experts at EP8 (``--net k3``): the latent hidden, 112 experts a rank, no clamp
NET_K3 = dict(
    hidden=3584,
    inter=3072,
    experts=896,
    topk=16,
    swiglu_limit=None,
    act="situv2",
    situ_betas=(4.0, 25.0),
)


#: ``--comb-rows``: the ops' ``comb_rows=`` (empty: the op's default)
COMB_ROWS = {}


def _op_kw():
    """``act=`` and its ``swiglu_alpha=`` / betas for the op (none for silu) and
    ``comb_rows=`` (``--comb-rows``)."""
    act = {}
    if NET["act"] == "swigluoai":
        act = dict(act=NET["act"], swiglu_alpha=NET["swiglu_alpha"])
    elif NET["act"] == "situv2":
        b, lb = NET["situ_betas"]
        act = dict(act=NET["act"], situ_beta=b, situ_linear_beta=lb)
    return {**act, **COMB_ROWS}


#: Per-row relative error against the emulated reference; fp8 noise is ~1e-2.
ROW_TOL = 0.08
#: Per-row error of a small-path call against the BF16-row reference.
#: Against a mixed reference a row also gets twice its own FP8 rounding (``check(..., bf16_ref=)``).
SMALL_ROW_TOL = 0.02
#: relL2 limit of a small-path call against its reference (the bench's ``L2_TOL``).
L2_TOL = 0.02
#: A big-path call with BF16 rows against the BF16-row reference: per-row error (``ROW_TOL`` on
#: ``MAX_TOKENS_NET``, whose top-1 rows over 256 activations are noisier) and relL2.
B16_ROW_TOL = 0.03
B16_L2_TOL = 0.01
#: Spans both GEMM1 tile heights (64 rows up to 1024 tokens, 128 above), one token,
#: a count that is not a multiple of anything, and a return to a count seen before.
M_PLAN = (1024, 1, 4096, 777, 128, 1024)
#: ``--case max_tokens``: a shape whose GEMM1 tile table fits at the largest ``m_max`` (1 << 15) on 4 ranks
MAX_TOKENS_NET = dict(hidden=2048, inter=256, experts=16, topk=1)
#: ``--case small`` (m_max 256): every token bucket of the small path, 0 and the capacity.
SMALL_M_MAX = 256
SMALL_PLAN = (0, 1, 2, 3, 5, 8, 16, 24, 64, 128, 200, 256)
#: ``--case mixed``: one instance with both paths (small up to 512 tokens by the hint).
MIXED_M_MAX, MIXED_CAP = 4096, 512
#: ``--case passes`` (M3, m_max 32768): tokens per rank past one pass (16384 on 8 ranks)
PASSES_T = 17000
#: the uneven small call of the plan (one rank at the capacity, two at 0)
UNEVEN = (256, 1, 0, 17, 3, 0, 128, 5)
#: an uneven big-path call whose ranks fall on both sides of the per-call build thresholds (GEMM1 tile height,
#: single-workgroup layout, GEMM2 item, streamed weights): rank r runs SPREAD[r]
SPREAD = (2048, 700, 300, 0, 4096, 17, 1024, 129)
#: ``--case edges``: at most 64 tokens (the one-block prepare) on every rank but one, which has EDGE_BIG
EDGE_SOLO, EDGE_BIG = (64, 17, 1, 0, 33, 64, 5, 48), 1024
#: ``--case edges``: the largest pass and just below it (at top-16: 128 inv slots a combine block, and fewer)
EDGE_FULL = (4096, 4095, 4096, 0, 3585, 4096, 512, 4033)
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


def _zipf_order(salt):
    """Each expert's place in the zipf route's hot order at ``salt`` (0 = hottest)."""
    E = NET["experts"]
    perm = torch.randperm(E, generator=torch.Generator().manual_seed(4242))
    return torch.empty(E).scatter_(0, perm.roll(-salt), torch.arange(E).float())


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
        slots and every 7th token's whole row are ``-1`` (no expert); ``zipf``: zipf(1.0) over the
        experts (topk distinct), the hot order a fixed shuffle rotated by ``salt``."""
        H, E, K = NET["hidden"], NET["experts"], NET["topk"]
        g = torch.Generator(device="cuda").manual_seed(7919 * salt + src)
        x = torch.randn((tokens, H), device="cuda", generator=g).to(torch.bfloat16)
        if kind == "zipf":
            rank_of = _zipf_order(salt)
            u = torch.rand((tokens, E), device="cuda", generator=g).clamp_min(1e-20)
            # Gumbel top-k: K draws without replacement, p(e) ~ 1 / (1 + rank_of[e])
            scores = -torch.log1p(rank_of.cuda()) - torch.log(-torch.log(u))
        else:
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

    def reference(self, tokens, salt, kind="uniform", rows="fp8", fp8_from=None):
        """This rank's output for every rank's ``tokens[src]`` inputs at ``salt``. ``rows``: ``fp8``
        rounds each weighted expert row to MX fp8 (the big path's combine), ``bf16`` does not (the
        small path's BF16 rows); with ``fp8_from`` ({rank: its bf16_head_tokens}) the rows of those ranks'
        experts to tokens from the head on are MX fp8 (a small-path call with FP8 rows).
        """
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
                if lim:
                    gate, up = gate.clamp(max=lim), up.clamp(-lim, lim)
                if NET["act"] == "situv2":
                    b, lb = NET["situ_betas"]
                    act = b * torch.tanh(gate / b) * torch.sigmoid(gate)
                    act = mx_fp8(act * lb * torch.tanh(up / lb))
                elif NET["act"] == "swigluoai":
                    act = mx_fp8(
                        gate * torch.sigmoid(NET["swiglu_alpha"] * gate) * (up + 1.0)
                    )
                else:
                    act = mx_fp8(F.silu(gate) * up)
                y = (act @ self.w2[le].float().T) * wts[t, k, None]
                if rows == "fp8":
                    y = mx_fp8(y)
                elif fp8_from and self.rank in fp8_from:
                    y = torch.where((t >= fp8_from[self.rank])[:, None], mx_fp8(y), y)
                out[src].index_add_(0, t, y)
        host = out.cpu()
        dist.all_reduce(host)
        return host[self.rank, : tokens[self.rank]].cuda()


def check(out, ref, tol=ROW_TOL, bf16_ref=None, l2=None):
    """(ok, rows over their tolerance, worst row rel. error, relL2, worst row error / its tolerance) of this
    rank's output. A reference row of zeros (a token of only ``-1`` ids) must come back as zeros. ``l2``: a
    limit on relL2 against ``ref`` too (``L2_TOL`` on the small path, as the bench; ``B16_L2_TOL`` on the big path
    with BF16 rows).

    ``bf16_ref`` (collective): ``ref`` is a call's mixed reference (``fp8_from=``) and ``bf16_ref`` the same
    call with BF16 rows. Row ``i``'s tolerance is ``tol + 2 * q_i``, ``q_i = |ref_i - bf16_ref_i| / |ref_i|``
    (its own FP8 rounding; 0 on a row of BF16 rows only): the kernel rounds values that agree with the
    reference's to within the BF16 gate on the same 1x32 grid, and each rounding moves the row by about
    ``q_i``. The call's output (every rank) must also be no farther from ``ref`` than from ``bf16_ref``: the
    margin is about ``(2 * phi - 1) * |ref - bf16_ref|^2``, ``phi`` the share of 1x32 groups rounded as the
    reference does, so BF16 rows sent in place of FP8 ones, or a rounding that differs from the reference's,
    fail it when they cover more than about half of the call's FP8 rounding (BF16 rows from one sender of
    several can pass); it sees only rows the reference has in FP8. A lost, stale or doubled expert row that
    moves its token by more than the row tolerance, or a scale off on every group, exceeds it; dense changes
    below it, such as one 1x32 group a token doubled or zeroed, exceed ``l2``. A scale rule that differs on a
    minority of groups, or smaller group-level changes, pass."""
    closer = True
    if bf16_ref is not None:
        d = torch.zeros(2, dtype=torch.float64)
        if out.shape == ref.shape:
            for j, r in enumerate((ref, bf16_ref)):
                d[j] = float((out.float() - r.float()).square().sum())
        dist.all_reduce(d)
        closer = bool(d[0] <= d[1])
    out, ref = out.float(), ref.float()
    if out.shape != ref.shape:
        return False, -2, float("nan"), float("nan"), float("nan")
    if out.numel() == 0:
        return closer, 0, 0.0, 0.0, 0.0
    if not torch.isfinite(out).all():
        return False, -1, float("nan"), float("nan"), float("nan")
    zero = ref.norm(dim=1) == 0
    den = ref.norm(dim=1).clamp_min(1e-6)
    err = (out - ref).norm(dim=1) / den
    err = torch.where(zero, out.abs().amax(dim=1), err)
    lim = tol
    if bf16_ref is not None:
        lim = tol + 2 * (ref - bf16_ref.float()).norm(dim=1) / den
    bad = int((err > lim).sum())
    rel = float((out - ref).norm() / ref.norm().clamp_min(1e-6))
    frac = round(float((err / lim).max()), 3)
    ok = bad == 0 and closer and (l2 is None or rel <= l2)
    return ok, bad, round(float(err.max()), 4), round(rel, 5), frac


# --- the small path ----------------------------------------------------------------------


def _small_cap(op) -> int:
    """The instance's small-path capacity (``MegaMoeOp._small_cap``; 0 = off)."""
    return int(op._small_cap)


def _is_small(op, max_tokens=None) -> bool:
    """The op's selection rule: small iff (the hint, else m_max) <= the largest one its small path serves (0: off)."""
    top = int(op._small_top)
    return top > 0 and (op.m_max if max_tokens is None else max_tokens) <= top


def _fp8_senders(op, model, tokens, salt, kind="uniform"):
    """{rank: its bf16_head_tokens} of the ranks whose GEMM2 sends FP8 rows in this small-path call, by the
    kernel's plan rule: a bucket (by the rank's tokens) without tok_done / bf16_rows_always, and at least
    512 * (topk + 1) rows routed to the rank or 256 to one of its experts."""
    sp = op._small
    kern = getattr(sp, "kmod", None)
    if kern is None or not hasattr(kern, "_HOT_EXPERT_MIN_ROWS"):
        from mori.ops.mega_moe._vendor.small import kernel as kern
    E, epr = NET["experts"], op.epr
    cnt = torch.zeros(E, dtype=torch.long)
    for src, n in enumerate(tokens):
        ids = model.inputs(src, n, salt, kind)[1]
        cnt += torch.bincount(ids[ids >= 0].long().flatten().cpu(), minlength=E)
    out = {}
    for r, n in enumerate(tokens):
        kw = sp.kwargs(sp.bucket(n))
        if kw.get("tok_done") or kw.get("bf16_rows_always"):
            continue
        c = cnt[r * epr : (r + 1) * epr]
        if int(c.max()) >= kern._HOT_EXPERT_MIN_ROWS or int(
            c.sum()
        ) >= kern._fp8_rows_min_rows(NET["topk"]):
            out[r] = int(kw.get("bf16_head_tokens", 0))
    return out


def _verify(op, model, out, tokens, salt, kind="uniform", max_tokens=None):
    """:func:`check` of ``out`` against the reference of the path the call took and its return rows (a small call with
    FP8 rows: the closer of the BF16-row and the call's own mixed reference that passes).
    """
    b16 = getattr(op, "comb_rows", "fp8") == "bf16"
    if not _is_small(op, max_tokens):
        if not b16:
            return check(out, model.reference(tokens, salt, kind, rows="fp8"), ROW_TOL)
        top = all(NET[k] == v for k, v in MAX_TOKENS_NET.items())
        tol = ROW_TOL if top else B16_ROW_TOL
        return check(
            out, model.reference(tokens, salt, kind, rows="bf16"), tol, l2=B16_L2_TOL
        )
    rb = model.reference(tokens, salt, kind, rows="bf16")
    r = check(out, rb, SMALL_ROW_TOL, l2=L2_TOL)
    f8 = _fp8_senders(op, model, tokens, salt, kind)
    if f8:
        ref = model.reference(tokens, salt, kind, rows="bf16", fp8_from=f8)
        m = check(out, ref, SMALL_ROW_TOL, rb, L2_TOL)
        if m[0] and (not r[0] or m[3] < r[3]):
            r = m
    return r


# --- cases -----------------------------------------------------------------------------


def case_correct(op, model, world, plan=M_PLAN, graph_ts=(1000,)):
    """``plan`` on one instance, then a graph per ``graph_ts`` entry (a count, or one per
    rank), each replayed twice with fresh inputs (the graphs' replays interleaved). Each graph is
    captured at counts never called before, into an ``out`` allocated inside the capture: after
    ``warmup()`` that needs no earlier call."""
    checks, ok = [], True
    for i, m in enumerate(plan):
        x, ids, wts = model.inputs(model.rank, m, salt=i)
        out = op(x, wts, ids).clone()
        r = _verify(op, model, out, [m] * world, i)
        checks.append([m, *r[1:]])
        ok &= r[0]
    graphs = []
    for gi, m in enumerate(graph_ts):
        ts = list(m) if isinstance(m, (list, tuple)) else [m] * world
        x, ids, wts = model.inputs(model.rank, ts[model.rank], salt=100 + 10 * gi)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y = torch.empty(
                (ts[model.rank], NET["hidden"]), dtype=torch.bfloat16, device="cuda"
            )
            op(x, wts, ids, out=y)
        graphs.append((ts, 100 + 10 * gi, g, x, ids, wts, y))
    for step in (1, 2):
        for ts, base, g, x, ids, wts, y in graphs:
            salt = base + step
            nx, nids, nwts = model.inputs(model.rank, ts[model.rank], salt=salt)
            x.copy_(nx), ids.copy_(nids), wts.copy_(nwts)
            y.fill_(float("nan"))
            torch.cuda.synchronize()
            dist.barrier()
            g.replay()
            torch.cuda.synchronize()
            r = _verify(op, model, y, ts, salt)
            name = ts[0] if len(set(ts)) == 1 else "uneven"
            label = f"graph/{salt}" if len(graphs) == 1 else f"graph{name}/{salt}"
            checks.append([label, *r[1:]])
            ok &= r[0]
    return {"ok": ok, "checks": checks}


def case_skew(op, model, world, tokens=None):
    """Back-to-back calls with no host sync between them, a different token count on
    every rank, and a different rank late by ~10 ms on each call."""
    tokens = tokens or [max(1, 2048 - 211 * r) for r in range(world)]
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
    res = [_verify(op, model, o, tokens, 200 + j) for j, o in enumerate(outs)]
    return {"ok": all(r[0] for r in res), "checks": [r[1:] for r in res]}


def case_uneven(op, model, world, calls=3):
    """``UNEVEN`` token counts, rotated over the ranks per call, back to back with no host
    sync: each call mixes every size class on the ranks, 0 included."""
    toks = [[UNEVEN[(r + j) % len(UNEVEN)] for r in range(world)] for j in range(calls)]
    ins = [
        model.inputs(model.rank, t[model.rank], salt=250 + j)
        for j, t in enumerate(toks)
    ]
    torch.cuda.synchronize()
    dist.barrier()
    outs = [op(x, wts, ids).clone() for x, ids, wts in ins]
    torch.cuda.synchronize()
    res = [
        _verify(op, model, o, t, 250 + j) for j, (o, t) in enumerate(zip(outs, toks))
    ]
    return {
        "ok": all(r[0] for r in res),
        "checks": [[t[model.rank], *r[1:]] for r, t in zip(res, toks)],
    }


def _all_ok(ok) -> bool:
    """Whether every rank's ``ok`` holds (collective)."""
    oks = [None] * dist.get_world_size()
    dist.all_gather_object(oks, bool(ok))
    return all(oks)


def case_edges(op, model, world):
    """``need``: one rank at ``EDGE_BIG`` tokens (it starts an expert once ``need`` chunks of each source have
    landed), the others at ``EDGE_SOLO`` (one workgroup writes ``need``, a thread an expert). The words, zeroed
    before the call, must hold the source's whole run for every expert. ``stale``: the same call after one of
    ``m_max`` tokens on every rank, whose larger words would keep a rank with a stale one waiting for good, so only
    if ``need`` passed. ``full``: back-to-back calls at ``EDGE_FULL``."""
    a, rank, checks, ok = op.prep.arena, model.rank, [], True
    shape = (a.npes, a.experts_per_rank)
    words = from_gpu_ptr(op.prep.mem.ptr + a.off_need, shape, torch.int32)
    for salt, big in ((900, world // 2), (901, world - 1)):
        ts = [EDGE_SOLO[r % len(EDGE_SOLO)] for r in range(world)]
        ts[big] = EDGE_BIG
        x, ids, wts = model.inputs(rank, ts[rank], salt)
        words.zero_()
        torch.cuda.synchronize()
        dist.barrier()
        out = op(x, wts, ids).clone()
        torch.cuda.synchronize()
        dist.barrier()
        wrong = {}  # {source: experts whose word is not its run's chunks}
        for s in range(world):
            sid = model.inputs(s, ts[s], salt)[1]
            rows = int(((sid >= 0) & (sid // model.epr == rank)).any(1).sum())
            n = int((words[s] != a.host_chunks(rows)).sum())
            if n and s != big:
                wrong[s] = n
        r = _verify(op, model, out, ts, salt)
        checks.append([big, ts[rank], wrong, *r[1:]])
        ok &= r[0] and not wrong
    res = {"need": {"ok": ok, "checks": checks}}
    if not _all_ok(ok):
        return res
    x, ids, wts = model.inputs(rank, op.max_tok, 910)
    op(x, wts, ids)
    x, ids, wts = model.inputs(rank, ts[rank], 911)
    r = _verify(op, model, op(x, wts, ids).clone(), ts, 911)
    res["stale"] = {"ok": r[0], "checks": [ts[rank], *r[1:]]}
    res["full"] = case_skew(op, model, world, list(EDGE_FULL[:world]))
    return res


def case_routes(op, model, world, routes=None):
    """Every route on rank 0's experts (rank 0 receives every row: P2P fallback rows), ``-1`` ids,
    and the last rank with no tokens (``routes``: (kind, tokens per rank) pairs)."""
    routes = routes or (
        ("hot", [2048] * world),
        ("minus1", [1024] * world),
        ("uniform", [1024] * (world - 1) + [0]),
    )
    checks, ok = [], True
    for kind, tokens in routes:
        salt = 300 + len(checks)
        x, ids, wts = model.inputs(model.rank, tokens[model.rank], salt, kind)
        out = op(x, wts, ids).clone()
        r = _verify(op, model, out, tokens, salt, kind)
        checks.append([kind, tokens[model.rank], *r[1:]])
        ok &= r[0]
    return {"ok": ok, "checks": checks}


def case_fp8_rows(op, model, world, seed=0):
    """Small calls in which some rank sends FP8 rows (a zipf expert of >= 256 rows, every route on rank 0, and
    uneven zipf with ranks at 0-3 tokens), each checked against its own mixed reference only (``check(...,
    bf16_ref=)``, ``L2_TOL``); the BF16-row reference's relL2 is recorded next to it. A call without an FP8
    sender fails. The uneven counts are rotated so that the rank of the zipf's hottest expert has 256 tokens:
    that expert is in ~65 % of the tokens, about 590 / 330 rows of the call's 912 / 515 (EP8 / EP4), so its
    rank sends FP8 rows at any ``seed`` (which moves the salts). With BF16 combine rows (``comb_rows="bf16"``)
    no rank sends FP8 rows: the same calls against the BF16-row reference."""
    ep8 = world == 8
    fp8 = getattr(op, "comb_rows", "fp8") == "fp8"
    unev = (256, 64, 0, 3, 200, 256, 5, 128) if ep8 else (256, 3, 0, 256)
    routes = (
        ("zipf", [64 if ep8 else 256] * world),
        ("hot", [128 if ep8 else 256] * world),
        ("zipf", None),
    )
    checks, ok = [], True
    for kind, tokens in routes:
        salt = 1300 + 10 * seed + len(checks)
        if tokens is None:
            hot = int(_zipf_order(salt).argmin()) // model.epr
            tokens = [unev[(r - hot) % world] for r in range(world)]
        x, ids, wts = model.inputs(model.rank, tokens[model.rank], salt, kind)
        out = op(x, wts, ids).clone()
        f8 = _fp8_senders(op, model, tokens, salt, kind)
        bref = model.reference(tokens, salt, kind, rows="bf16")
        rb = check(out, bref, SMALL_ROW_TOL)
        ref = model.reference(tokens, salt, kind, rows="bf16", fp8_from=f8)
        rm = check(out, ref, SMALL_ROW_TOL, bref, L2_TOL)
        checks.append([kind, tokens[model.rank], sorted(f8), *rm[1:], rb[3]])
        ok &= rm[0] and (bool(f8) or not fp8)
    return {"ok": ok, "checks": checks}


def case_layers(comm, model, model_b, world, m_max, m=1024, canary=0):
    """One instance with no bound weights serving two layers (``expert_weights=`` per call), the
    second into a caller-owned ``out=``, then layer A again. ``canary`` > 0: ``out=`` is the
    head of a NaN buffer ``canary`` rows longer, whose tail must stay NaN."""
    checks, ok = [], True
    with MegaMoeOp(
        comm, experts=NET["experts"], topk=NET["topk"], hidden=NET["hidden"], inter=NET["inter"],
        m_max=m_max, swiglu_limit=NET["swiglu_limit"], **_op_kw(),
    ) as op:  # fmt: skip
        if canary:
            full = torch.full(
                (m + canary, NET["hidden"]),
                float("nan"),
                dtype=torch.bfloat16,
                device="cuda",
            )
            buf = full[:m]
        else:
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
            r = _verify(op, mdl, out, [m] * world, 400)
            checks.append([name, *r[1:]])
            ok &= r[0]
        ok &= (
            op(x, wts, ids, expert_weights=model.packed, out=buf).data_ptr()
            == buf.data_ptr()
        )
        torch.cuda.synchronize()
        if canary:
            tail = bool(torch.isnan(full[m:]).all())
            checks.append(["canary", tail])
            ok &= tail
        comm.barrier()
    return {"ok": ok, "checks": checks}


def case_p2p(comm, model, world, m_max):
    """A return send buffer too small for every row (``send_slack=0.25``): the rows past it take
    the P2P fallback (CU stores into the token owner's ``comb_inp``)."""
    with MegaMoeOp(
        comm, experts=NET["experts"], topk=NET["topk"], hidden=NET["hidden"], inter=NET["inter"],
        m_max=m_max, expert_weights=model.packed, swiglu_limit=NET["swiglu_limit"], send_slack=0.25, **_op_kw(),
    ) as op:  # fmt: skip
        m = m_max
        x, ids, wts = model.inputs(model.rank, m, salt=500)
        out = op(x, wts, ids).clone()
        r = _verify(op, model, out, [m] * world, salt=500)
        st = op.stats()
        torch.cuda.synchronize()
        comm.barrier()
    return {
        "ok": r[0],
        "checks": [m, *r[1:]],
        "rows": st["p2p_rows"],
        "misplaced": st["misplaced_rows"],
    }


def case_big(op, model, world):
    """Above 4096 tokens per rank and a count that is not a power of two."""
    checks, ok = [], True
    for i, m in enumerate((8192, 5000)):
        x, ids, wts = model.inputs(model.rank, m, salt=600 + i)
        out = op(x, wts, ids).clone()
        r = _verify(op, model, out, [m] * world, salt=600 + i)
        checks.append([m, *r[1:]])
        ok &= r[0]
    return {"ok": ok, "checks": checks}


def case_passes(op, model, world):
    """Past one pass (``op.max_tok``; M3 on 8 ranks: 16384) a call runs as several, split by
    ``max_tokens`` (else ``m_max``): every rank at ``PASSES_T``, uneven counts (0 and 1
    included), a call without ``max_tokens`` (its second pass empty), then a graph of a two-pass
    call replayed with fresh inputs. ``out`` starts as NaN, so a pass that writes no row fails.
    """
    m, hidden = PASSES_T, NET["hidden"]
    checks, ok = [["pass", op.max_tok]], op.max_tok < m
    uneven = [m, 0, m // 2, 1, 16385, 777, 12000, 16384][:world]
    for i, (ts, hint) in enumerate(
        (([m] * world, m), (uneven, m), ([1000] * world, None))
    ):
        t = ts[model.rank]
        x, ids, wts = model.inputs(model.rank, t, salt=800 + i)
        out = torch.full((t, hidden), float("nan"), dtype=torch.bfloat16, device="cuda")
        op(x, wts, ids, out=out, **({} if hint is None else dict(max_tokens=hint)))
        r = _verify(op, model, out, ts, salt=800 + i, max_tokens=hint)
        checks.append([t, hint, *r[1:]])
        ok &= r[0]
    x, ids, wts = model.inputs(model.rank, m, salt=810)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = torch.empty((m, hidden), dtype=torch.bfloat16, device="cuda")
        op(x, wts, ids, out=y, max_tokens=m)
    nx, nids, nwts = model.inputs(model.rank, m, salt=811)
    x.copy_(nx), ids.copy_(nids), wts.copy_(nwts)
    y.fill_(float("nan"))
    torch.cuda.synchronize()
    dist.barrier()
    g.replay()
    torch.cuda.synchronize()
    r = _verify(op, model, y, [m] * world, salt=811, max_tokens=m)
    checks.append(["graph", m, *r[1:]])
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
        r = _verify(op, model, out, [m] * world, salt=700 + i)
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
        "experts_128_per_rank": dict(experts=128 * world, expert_weights=None),
        "experts_over_128_per_rank": dict(experts=129 * world, expert_weights=None),
        # W1 of 2 GiB at 64 experts a rank, and V4 Pro's at 98
        "w1_2gib": dict(experts=64 * world, hidden=8192, inter=4096, expert_weights=None),
        "w1_2gib_98": dict(experts=98 * world, hidden=7168, inter=3072, expert_weights=None),
        "hidden_not_256": dict(hidden=H - 128),
        "experts_not_divisible": dict(experts=E - 1),
        "topk_zero": dict(topk=0),
        "weights_wrong_size": dict(expert_weights=weights._replace(w2=weights.w2[1:])),
        "weights_not_preshuffled_type": dict(expert_weights=tuple(weights)),
        "m_max_not_pow2": dict(m_max=100),
        "m_max_too_large": dict(m_max=1 << 16),
        "swiglu_limit_zero": dict(swiglu_limit=0.0),
        "situ_no_betas": dict(act="situv2"),
        "situ_with_limit": dict(act="situv2", situ_beta=4.0, situ_linear_beta=25.0, swiglu_limit=10.0),
        "situ_betas_for_silu": dict(situ_beta=4.0, situ_linear_beta=25.0),
    }.items():  # fmt: skip
        out[name] = _outcome(lambda: MegaMoeOp(comm, **{**base, **kw}).close())
    if world == 8:
        # V4 Pro EP8 sends wide FP8 rows on the small path, written through at cache scope 1
        pro = dict(
            experts=384,
            topk=6,
            hidden=7168,
            inter=3072,
            m_max=256,
            small=256,
            comb_rows="fp8",
        )
        out["small_coh_wide_fp8"] = _outcome(lambda: MegaMoeOp(comm, **pro).close())
        # an explicit small path with an activation its layout's tables are not for (also with the shared expert)
        oai = dict(act="swigluoai", swiglu_limit=7.0)
        flash = dict(pro, hidden=5120, inter=2304, **oai)
        out["small_wrong_act"] = _outcome(lambda: MegaMoeOp(comm, **flash).close())
        psh = dict(pro, m_max=512, small=512, shared_inter=3072, **oai)
        out["small_shared_v4_pro"] = _outcome(lambda: MegaMoeOp(comm, **psh).close())
        # Kimi K3: routed experts at EP8, both paths; not 224 experts a rank (EP4), nor its shared expert, nor another
        # activation on the small path
        k3 = {k: NET_K3[k] for k in ("experts", "topk", "hidden", "inter", "act")}
        k3.update(m_max=256, situ_beta=4.0, situ_linear_beta=25.0)
        for name, kw in {
            "k3": {},
            "k3_ep4": dict(experts=224 * world),
            "k3_small": dict(small=256),
            "k3_small_wrong_act": dict(
                small=256, situ_beta=None, situ_linear_beta=None, **oai
            ),
            "k3_shared": dict(shared_inter=3072),
        }.items():
            out[name] = _outcome(lambda: MegaMoeOp(comm, **{**k3, **kw}).close())
    # ranks that disagree must raise on every rank, whatever the setting sizes
    r0 = comm.rank == 0
    for name, kw in {
        "ranks_differ_comb_rows": dict(comb_rows="fp8" if r0 else "bf16"),
        "ranks_differ_m_max": dict(m_max=256 if r0 else 1024),
    }.items():
        out[name] = _outcome(
            lambda: MegaMoeOp(comm, **{**base, "expert_weights": None, **kw}).close()
        )
    # hidden a multiple of 256 but not of 512: 256 x 256 GEMM2 items, not the 128 x 512 ones
    odd = {**base, "expert_weights": None, "hidden": H - 256, "inter": 3072}

    def odd_items():
        with MegaMoeOp(comm, **odd) as op:
            assert op._g2 == (), op._g2

    out["g2_item_hidden_256"] = _outcome(odd_items)
    aiter_w = MegaMoeWeights.from_aiter(*shaped)
    out["from_aiter_ok"] = _outcome(
        lambda: MegaMoeOp(comm, **{**base, "expert_weights": aiter_w}).close()
    )
    bad = (shaped[0], shaped[1], shaped[2].view(epr, inter // 2, H), shaped[3])
    out["from_aiter_bad_shape"] = _outcome(lambda: MegaMoeWeights.from_aiter(*bad))
    return out


def case_stress(op, model, world, calls=200, tmax=16):
    """``calls`` back-to-back calls with no host sync: call ``j`` gives rank ``r``
    ``hash((j, r)) % (tmax + 1)`` tokens (often 0) at salt ``700 + j``, and rank ``j % world``
    is late by ~2 ms; every output is cloned and checked at the end."""
    toks = [[hash((j, r)) % (tmax + 1) for r in range(world)] for j in range(calls)]
    ins = [
        model.inputs(model.rank, t[model.rank], salt=700 + j)
        for j, t in enumerate(toks)
    ]
    torch.cuda.synchronize()
    dist.barrier()
    outs = []
    for j, (x, ids, wts) in enumerate(ins):
        if j % world == model.rank:
            torch.cuda._sleep(4_000_000)
        outs.append(op(x, wts, ids).clone())
    torch.cuda.synchronize()
    res = [
        _verify(op, model, o, t, 700 + j) for j, (o, t) in enumerate(zip(outs, toks))
    ]
    bad = [
        [j, t[model.rank], *r[1:]]
        for j, (r, t) in enumerate(zip(res, toks))
        if not r[0]
    ]
    return {"ok": not bad, "checks": bad[:8], "calls": calls,
            "max_row_err": max(r[2] for r in res), "relL2": max(r[3] for r in res)}  # fmt: skip


def case_mixed(op, model, world):
    """Small and big calls on one instance back to back with no host sync, the hint
    (``max_tokens=``, the EP-wide max of T) choosing the path; a rank late by ~10 ms on call 1
    (big after small) and another on call 2 (small after big)."""
    plan = (  # (tokens per rank, pass the hint)
        ([16] * world, True),
        ([1024] * world, False),
        ([r % 2 for r in range(world)], True),
        ([777] * world, True),  # a hint above the cap: big
        ([0] * world, True),
        ([UNEVEN[r % len(UNEVEN)] for r in range(world)], True),
        ([320] * world, True),  # bucket 256, paired GEMM1 tiles
        ([512] * world, True),  # bucket 512, paired GEMM1 tiles
    )
    ins = [
        model.inputs(model.rank, t[model.rank], salt=1000 + j)
        for j, (t, _) in enumerate(plan)
    ]
    torch.cuda.synchronize()
    dist.barrier()
    outs = []
    for j, ((x, ids, wts), (t, hint)) in enumerate(zip(ins, plan)):
        if j in (1, 2) and j % world == model.rank:
            torch.cuda._sleep(20_000_000)
        outs.append(op(x, wts, ids, max_tokens=max(t) if hint else None).clone())
    torch.cuda.synchronize()
    checks, ok = [], True
    for j, (o, (t, hint)) in enumerate(zip(outs, plan)):
        mt = max(t) if hint else None
        r = _verify(op, model, o, t, 1000 + j, max_tokens=mt)
        checks.append(
            [t[model.rank], mt, "small" if _is_small(op, mt) else "big", *r[1:]]
        )
        ok &= r[0]
    return {"ok": ok, "checks": checks}


def case_mixed_graph(op, model, world):
    """One CUDA graph of [small (1-3 tokens a rank, hinted), big (1024)], captured with no
    earlier call, each into its own ``out=`` allocated inside the capture, replayed twice with
    fresh inputs."""
    st, bt = [1 + r % 3 for r in range(world)], [1024] * world
    ins = [(t, hint, salt, *model.inputs(model.rank, t[model.rank], salt))
           for t, hint, salt in ((st, max(st), 1100), (bt, None, 1110))]  # fmt: skip
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    calls = []
    with torch.cuda.graph(g):
        for t, hint, salt, x, ids, wts in ins:
            out = torch.empty(
                (t[model.rank], NET["hidden"]), dtype=torch.bfloat16, device="cuda"
            )
            op(x, wts, ids, max_tokens=hint, out=out)
            calls.append((t, hint, salt, x, ids, wts, out))
    checks, ok = [], True
    for step in (1, 2):
        for t, hint, salt, x, ids, wts, out in calls:
            nx, nids, nwts = model.inputs(model.rank, t[model.rank], salt + step)
            x.copy_(nx), ids.copy_(nids), wts.copy_(nwts)
            out.fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier()
        g.replay()
        torch.cuda.synchronize()
        for t, hint, salt, x, ids, wts, out in calls:
            r = _verify(op, model, out, t, salt + step, max_tokens=hint)
            path = "small" if _is_small(op, hint) else "big"
            checks.append([f"{path}/{salt + step}", t[model.rank], *r[1:]])
            ok &= r[0]
    del g
    return {"ok": ok, "checks": checks}


def case_hint_rejects(op, model):
    """What a call refuses (every rank alike): a hint below the rank's T, a hint above m_max."""
    x, ids, wts = model.inputs(model.rank, 16, salt=1200)
    out = {
        name: _outcome(lambda mt=mt: op(x, wts, ids, max_tokens=mt))
        for name, mt in (("hint_below_tokens", 8), ("hint_above_m_max", 2 * op.m_max))
    }
    torch.cuda.synchronize()
    return out


def case_small_reject(comm):
    """What the constructor refuses with ``small=``: a cap on a shape without a small-path layout (64 experts),
    and a cap that is not 256 / 512."""
    flash = dict(experts=64, topk=6, hidden=5120, inter=2304, swiglu_limit=10.0)
    m3 = dict(experts=NET["experts"], topk=NET["topk"], hidden=NET["hidden"], inter=NET["inter"],
              swiglu_limit=NET["swiglu_limit"], **_op_kw())  # fmt: skip
    return {
        name: _outcome(lambda kw=kw: MegaMoeOp(comm, m_max=128, **kw).close())
        for name, kw in (
            ("small_on_flash", dict(small=256, **flash)),
            ("small_not_a_cap", dict(small=128, **m3)),
        )
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--case",
        choices=(
            "all",
            "big",
            "max_tokens",
            "edges",
            "reject",
            "small",
            "fp8rows",
            "mixed",
            "passes",
        ),
        required=True,
    )
    p.add_argument(
        "--net",
        choices=("flash", "m3", "v4flash", "k3"),
        default="flash",
        help="flash: V4-Flash with 64 experts; m3: MiniMax M3 (the small path's shape); v4flash: V4.1-Flash with "
        "384 experts; k3: Kimi K3's routed experts",
    )
    p.add_argument(
        "--act",
        choices=("silu", "swigluoai"),
        default=None,
        help="override the net's; swigluoai: MiniMax M3's activation (alpha 1.702, limit 7.0)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="the expert weights' seed (fp8rows: also the salts)",
    )
    p.add_argument(
        "--comb-rows",
        choices=("fp8", "bf16"),
        default=None,
        help="the ops' comb_rows= (default: the op's)",
    )
    args = p.parse_args()
    if args.comb_rows:
        COMB_ROWS["comb_rows"] = args.comb_rows
    if args.net == "m3":
        NET.update(NET_M3)
    elif args.net == "v4flash":
        NET.update(NET_V4FLASH)
    elif args.net == "k3":
        NET.update(NET_K3)
    if args.act == "swigluoai":
        NET.update(act="swigluoai", swiglu_alpha=1.702, swiglu_limit=7.0)
    elif args.act == "silu":
        NET.update(act="silu")
    rank, world, uid = _setup()
    small = args.case in ("small", "fp8rows", "mixed")
    results = []
    if small:
        # several ops in one process: MORI_FLUSH_L2_ON_UNCACHED_FREE (docs/fused-mega-moe.md)
        os.environ.setdefault("MORI_FLUSH_L2_ON_UNCACHED_FREE", "1")
    m_max = {
        "big": 8192,
        "max_tokens": 1 << 15,
        "passes": 1 << 15,
        "small": SMALL_M_MAX,
        "fp8rows": SMALL_M_MAX,
        "mixed": MIXED_M_MAX,
    }.get(args.case, max(M_PLAN))
    if args.case == "max_tokens":
        NET.update(MAX_TOKENS_NET)
    # mixed: an explicit cap (auto is off above m_max 512); small: auto
    skw = dict(small=MIXED_CAP) if args.case == "mixed" else {}
    vmm = MegaMoeOp.vmm_bytes_for(
        world,
        experts=NET["experts"],
        topk=NET["topk"],
        hidden=NET["hidden"],
        m_max=m_max,
        **skw,
        **COMB_ROWS,
    )
    if args.case == "all":
        # its later ops: a new one's device communicator can split the hole of a closed one's largest window
        vmm *= 2
    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        if args.case == "reject":
            results.append(("reject", case_reject(comm, world)))
        else:
            model = Model(rank, world, seed=args.seed)
            try:
                op = MegaMoeOp(
                    comm, experts=NET["experts"], topk=NET["topk"], hidden=NET["hidden"],
                    inter=NET["inter"], m_max=m_max, expert_weights=model.packed, swiglu_limit=NET["swiglu_limit"],
                    **_op_kw(), **skw,
                )  # fmt: skip
            except ValueError as e:
                if not skw:
                    raise
                results.append(
                    ("path", {"ok": True, "skip": f"small={MIXED_CAP} refused: {e}"})
                )
                return _report(results, rank, world)
            with op:
                cap = _small_cap(op)
                if small and not cap:
                    why = "the small path is off (unsupported shape / node)"
                    results.append(("path", {"ok": True, "skip": why}))
                    small = False
                elif small:
                    results.append(("path", {"ok": True, "cap": cap}))
                if args.case == "big":
                    # warmup() runs every build with nothing routed
                    op.warmup()
                    results.append(("big", case_big(op, model, world)))
                elif args.case == "small" and small:
                    op.warmup()
                    # v4flash: sizes whose ranks all keep BF16 rows (no expert gets 256 rows)
                    big = 16 if args.net == "v4flash" else 256
                    routes = (
                        ("hot", [big] * world),
                        ("minus1", [128] * world),
                        ("uniform", [128] * (world - 1) + [0]),
                        ("zipf", [16] * world),
                        (
                            "zipf",
                            [256 // world if args.net == "v4flash" else 256] * world,
                        ),
                    )
                    tok = [max(0, 256 - 37 * r) for r in range(world)]
                    gts = (1, 256, [UNEVEN[r % len(UNEVEN)] for r in range(world)])
                    results.append(
                        ("correct", case_correct(op, model, world, SMALL_PLAN, gts))
                    )
                    results.append(("uneven", case_uneven(op, model, world)))
                    results.append(("skew", case_skew(op, model, world, tok)))
                    results.append(("routes", case_routes(op, model, world, routes)))
                    results.append(("stress", case_stress(op, model, world)))
                elif args.case == "fp8rows" and small and cap:
                    op.warmup()
                    results.append(
                        ("fp8rows", case_fp8_rows(op, model, world, args.seed))
                    )
                elif args.case == "mixed" and small:
                    op.warmup()
                    results.append(("mixed", case_mixed(op, model, world)))
                    results.append(("mixed_graph", case_mixed_graph(op, model, world)))
                    results.append(("hint_rejects", case_hint_rejects(op, model)))
                elif args.case == "max_tokens":
                    results.append(("max_tokens", case_max_tokens(op, model, world)))
                elif args.case == "edges":
                    results.extend(case_edges(op, model, world).items())
                elif args.case == "passes":
                    results.append(("passes", case_passes(op, model, world)))
                elif args.case == "all":
                    op.self_test()
                    results.append(("self_test", {"ok": True}))
                    op.warmup()
                    built = sorted(op._builds)
                    results.append(("correct", case_correct(op, model, world)))
                    results.append(("skew", case_skew(op, model, world)))
                    spread = list(SPREAD[:world])
                    results.append(("spread", case_skew(op, model, world, spread)))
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
            # one instance at a time on a communicator sized for one
            if args.case == "all":
                results.append(
                    (
                        "layers",
                        case_layers(
                            comm, model, Model(rank, world, seed=1), world, m_max
                        ),
                    )
                )
                results.append(("p2p", case_p2p(comm, model, world, m_max)))
            elif args.case == "small" and small:
                mb = Model(rank, world, seed=1)
                results.append(
                    (
                        "layers",
                        case_layers(comm, model, mb, world, m_max, m=128, canary=16),
                    )
                )
            elif args.case == "mixed" and small:
                results.append(("small_reject", case_small_reject(comm)))
    return _report(results, rank, world)


def _report(results, rank, world):
    for key, res in results:
        gathered = [None] * world
        dist.all_gather_object(gathered, res)
        if rank == 0:
            print(
                "RESULT_JSON " + json.dumps({"case": key, "ranks": gathered}),
                flush=True,
            )
            skip = res.get("skip") if isinstance(res, dict) else None
            if skip:
                print(f"SKIP {key}: {skip}", flush=True)
    dist.barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
