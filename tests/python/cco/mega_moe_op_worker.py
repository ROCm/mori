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
``--case shared`` (``--net m3`` / ``v4flash`` / ``v4pro``; ``--shared-fmt mxfp4``): the shared expert in the op
(``shared_inter=``; MXFP8 1x32, 32x32 or 128x128 block scales, or MXFP4 weights) on both paths, without and with
``shared_dense=``, against the routed reference plus a torch-only shared expert (``SharedExpert``) at the same
tolerances, and calls of only ``-1`` ids against the shared expert alone; it needs neither aiter nor Triton (with
aiter importable the GEMM1 K split follows aiter's table).
``--net k3`` (Kimi K3's routed experts, 112 a rank on 8 ranks) with ``--case all`` and BF16 rows also runs the
combine at its slot limit (``case_edges``) and calls of two passes. ``--case keys``: whether ``warmup()`` makes every
build a call can choose, on every layout with schedule tables, without a launch.
An op with BF16 combine rows (``comb_rows="bf16"``, the default) is checked against the BF16-row reference on
the big path too, at ``B16_ROW_TOL`` a row (``ROW_TOL`` on ``MAX_TOKENS_NET``) and relL2 ``B16_L2_TOL``. Merged BF16 rows
move an output by less than that: ``case_merged`` checks their rule bit for bit. Merged FP8 rows move it by about the
row's own rounding, so the FP8-row reference takes them in where the output has them (``with_merges``).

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
from mori.ops.mega_moe import (
    MegaMoeOp,
    MegaMoeWeights,
    preshuffle_shared_weights,
    preshuffle_weights,
)
from mori.ops.mega_moe import dispatch as dispatch_mod
from mori.ops.mega_moe import op as op_mod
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
#: DeepSeek V4 Pro (``--net v4pro``)
NET_V4PRO = dict(NET, hidden=7168, inter=3072, experts=384)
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
#: ``--net``
NETS = dict(flash=dict(NET), v4flash=NET_V4FLASH, v4pro=NET_V4PRO, m3=NET_M3, k3=NET_K3)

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
#: relL2 limit of a small-path call, and of a big-path call with FP8 rows, against its reference (the bench's
#: ``L2_TOL``).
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
#: --case shared (on a MIXED_M_MAX instance): counts on the small path (hinted), on the big path, and one uneven
#: call a path with an empty rank (each rank its entry)
SH_SMALL = (1, 2, 17, 64, 200, 512)
SH_BIG = (513, 1500, 4096)
SH_UNEVEN = ((200, 1, 0, 17, 2, 512, 64, 3), (1500, 2, 0, 513, 4096, 1, 64, 700))
#: --case shared: the shared expert's weight format by net (``--shared-fmt mxfp4``: MiniMax M3's other checkpoint) and,
#: by format, (weight scale block, x / activation quant group, E2M1)
SH_NET_FMT = dict(m3="mxfp8", v4flash="v41", v4pro="pro")
SH_FMTS = dict(
    mxfp8=(1, 32, False),
    v41=(32, 32, False),
    pro=(128, 128, False),
    mxfp4=(1, 32, True),
)
#: --case shared: calls of only ``-1`` ids (the output is the shared expert alone) on both paths, at the big path's
#: BF16-row limits against :class:`SharedExpert`; their x has the first 32 values of every 128 times 2^SH_WIDE (W1 is 0
#: there), so the other 96 sink into E4M3's subnormals where the quant group is 128 and not where it is 32
SH_ONLY = (1, 64, 512, 513, 1500)
SH_WIDE = 16
#: ``--case shared2`` (K3's shared expert, a second output): its (hidden, inter); the calls of a decode instance (m_max
#: 512) and, with ``--m-max`` above it, those of the big path, 6000 tokens and the last uneven call as two passes
SHARED2 = (7168, 6144)
SH2_SMALL = (1, 17, 64, 150, 180, 300, 512)
SH2_BIG = (513, 1500, 4096, 6000)
SH2_UNEVEN = (
    (200, 1, 0, 17, 2, 512, 64, 3),
    (1500, 2, 0, 513, 4096, 1, 64, 700),
    (4097, 0, 6000, 1, 3000, 17, 4096, 129),
)
#: relL2 and per-row limits of its rows, and of ranks with fewer than 16 (one BF16 rounding of a saturated activation
#: value the other way moves a row by 5e-4)
SH2_TOL, SH2_FEW = (1e-3, 4e-3), 16
#: ``--case passes`` (M3, m_max 32768): tokens per rank past one pass (16384 on 8 ranks)
PASSES_T = 17000
#: the uneven small call of the plan (one rank at the capacity, two at 0)
UNEVEN = (256, 1, 0, 17, 3, 0, 128, 5)
#: an uneven big-path call whose ranks fall on both sides of the per-call build thresholds (GEMM1 tile height,
#: single-workgroup layout, GEMM2 item, streamed weights): rank r runs SPREAD[r]
SPREAD = (2048, 700, 300, 0, 4096, 17, 1024, 129)
#: ``case_edges``: calls without the plan (at most 256 tokens) on every rank but one, which has EDGE_BIG
#: (``max_tokens``: at most 256 * 4 / 3, where the lighter ranks still take the build of at most 256)
EDGE_SMALL, EDGE_BIG = (64, 17, 1, 0, 256, 64, 5, 48), 320
#: ``case_edges``: the largest pass and just below it (at top-16: 128 inv slots a combine block, and fewer)
EDGE_FULL = (4096, 4095, 4096, 0, 3585, 4096, 512, 4033)
#: ``--case keys``: the layouts with schedule tables, by ranks, and the instances ``(m_max, small)``: without and with
#: the small path, 16384 above one pass on some layouts
KEY_NETS = {8: ("v4flash", "v4pro", "m3", "k3"), 4: ("v4flash", "v4pro", "m3")}
KEY_INSTANCES = ((16384, None), (16384, 512), (8192, 512), (2048, None))
#: ``case_merged`` with fp8 rows: every rank merges in this call, none in an even one
MERGED_FP8 = (8192, 4096, 2048, 0)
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


def mx_fp8_w(w: torch.Tensor):
    """``[R, K]`` -> (E4M3 ``[R, K]``, E8M0 ``[R, K // 32]`` as uint8, dequantised fp32): :func:`mx_fp8`'s rounding."""
    R, K = w.shape
    g = w.float().view(R, K // 32, 32)
    e = torch.ceil(
        torch.log2(g.abs().amax(-1, keepdim=True).clamp_min(2.0**-100) / 448.0)
    )
    q = (g / torch.exp2(e)).to(torch.float8_e4m3fn)
    deq = (q.float() * torch.exp2(e)).view(R, K)
    return q.view(R, K), (e + 127).to(torch.uint8).view(R, K // 32), deq


def fp8_blocks(w: torch.Tensor, b: int):
    """``[R, K]`` -> (E4M3 ``[R, K]``, E8M0 ``[R // b, K // b]`` as uint8, dequantised fp32): one scale a ``b x b``
    block (DeepSeek V4's checkpoints), 2^ceil(log2(amax / 448))."""
    R, K = w.shape
    g = w.float().view(R // b, b, K // b, b)
    amax = g.abs().amax((1, 3), keepdim=True).clamp_min(2.0**-100)
    e = torch.ceil(torch.log2(amax / 448.0))
    q = (g / torch.exp2(e)).to(torch.float8_e4m3fn)
    deq = (q.float() * torch.exp2(e)).view(R, K)
    return q.view(R, K), (e + 127).to(torch.uint8).view(R // b, K // b), deq


def sh_quant(x: torch.Tensor, group: int, fp4: bool) -> torch.Tensor:
    """fp32 ``[..., K]`` through the shared expert's x / activation quant, dequantised: E4M3 in groups of ``group``
    (2^ceil(log2(amax / 448)), as :func:`mx_fp8`), or AITER's per_1x32 FP4 quant (``fp4``: 2^ceil(log2(amax / 6)),
    E2M1 to nearest, ties to even)."""
    if not fp4 and group == 32:
        return mx_fp8(x)
    shape = x.shape
    g = x.reshape(-1, shape[-1] // group, group)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-100)
    if not fp4:
        s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
        return ((g / s).to(torch.float8_e4m3fn).float() * s).reshape(shape)
    s = torch.exp2(torch.ceil(torch.log2(amax * (1.0 / 6.0))))
    v = g / s
    a = v.abs().clamp(max=6.0)
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    return (torch.round(a / step) * step * torch.sign(v) * s).reshape(shape)


def merge_marks(ids, epr, own):
    """``[T, K]`` of a merging call (README, Numerics): the slots that go alone (no expert, one of the token's rank
    ``own``, a token with a repeated id), and how many of the token's experts on the slot's rank have a higher id.
    """
    d = torch.where(ids >= 0, ids // epr, -1)
    a, b = ids[:, :, None], ids[:, None, :]
    above = ((d[:, :, None] == d[:, None, :]) & (b > a)).sum(-1)
    repeated = (((a == b) & (a >= 0)).sum(-1) > 1).any(1, keepdim=True)
    return (ids < 0) | (d == own) | repeated, above


def with_merges(out, ref, moves):
    """``ref`` (each expert row rounded by itself) with the merged rows ``out`` has: ``moves[d]`` is what rank ``d``'s
    merges change of it. A rank decides on the device whether it merges, so per token and rank the closer one counts.
    """
    err, res = out.float() - ref, ref
    for m in moves:
        merged = 2 * (err * m).sum(1) > m.square().sum(1)
        res = res + torch.where(merged[:, None], m, 0.0)
    return res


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
        self.w1, self.w2, self.refs = [], [], {}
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
        slots and every 7th token's whole row are ``-1`` (no expert); ``repeat``: every third token's
        last slot has its first one's expert again; ``zipf``: zipf(1.0) over the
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
        elif kind == "repeat":
            ids[::3, -1] = ids[::3, 0]
        return x, ids, w.softmax(-1)

    def reference(self, tokens, salt, kind="uniform", rows="fp8", fp8_from=None):
        """This rank's output for every rank's ``tokens[src]`` inputs at ``salt``. ``rows``: ``fp8``
        rounds each weighted expert row to MX fp8 (the big path's combine), ``bf16`` does not (the
        small path's BF16 rows); with ``fp8_from`` ({rank: its bf16_head_tokens}) the rows of those ranks'
        experts to tokens from the head on are MX fp8 (a small-path call with FP8 rows).
        """
        return self._reference(tokens, salt, kind, rows, fp8_from)[0]

    def merged_reference(self, out, tokens, salt, kind, most):
        """The ``fp8`` reference with the merged rows ``out`` has (:func:`with_merges`): a final row and the ``most`` at
        most below it leave as ``fp8`` of the sum of their bf16 rows."""
        return with_merges(out, *self._reference(tokens, salt, kind, "fp8", None, most))

    def _reference(self, tokens, salt, kind, rows, fp8_from, most=0):
        """The reference and, with ``most``, ``[world, T, hidden]``: what each rank's merges change of it."""
        key = (tuple(tokens), salt, kind, rows, repr(fp8_from), most)
        if key not in self.refs:
            self.refs[key] = self._compute(tokens, salt, kind, rows, fp8_from, most)
        return self.refs[key]

    def _compute(self, tokens, salt, kind, rows, fp8_from, most):
        inter, lim = NET["inter"], NET["swiglu_limit"]
        first = [sum(tokens[:r]) for r in range(self.world + 1)]
        ins = [self.inputs(src, t, salt, kind) for src, t in enumerate(tokens)]
        xq = torch.cat([mx_fp8(x.float()) for x, _, _ in ins])
        ids, wts = (torch.cat([i[j] for i in ins]) for j in (1, 2))
        head = (fp8_from or {}).get(self.rank)
        if head is not None:  # the rows whose expert row is MX fp8
            in_fp8 = torch.cat([torch.arange(t, device="cuda") >= head for t in tokens])
        # my experts' routes, by expert
        t, k = ((ids >= 0) & (ids // self.epr == self.rank)).nonzero(as_tuple=True)
        le = ids[t, k].long() - self.rank * self.epr
        order, sizes = le.argsort(stable=True), le.bincount(minlength=self.epr).tolist()
        out = torch.zeros((first[-1], NET["hidden"]), device="cuda")
        if most:
            src = [torch.full((n, 1), r, device="cuda") for r, n in enumerate(tokens)]
            alone, above = merge_marks(ids, self.epr, torch.cat(src))
            joins = ~alone & (above <= most)
            total, each = torch.zeros_like(out), torch.zeros_like(out)
        for w1, w2, t, k in zip(
            self.w1, self.w2, t[order].split(sizes), k[order].split(sizes)
        ):
            if t.numel() == 0:
                continue
            h = xq[t] @ w1.float().T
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
            y = (act @ w2.float().T) * wts[t, k, None]
            if most:
                j = joins[t, k]
                total.index_add_(0, t[j], y[j].bfloat16().float())
                each.index_add_(0, t[j], mx_fp8(y[j]))
            if rows == "fp8":
                y = mx_fp8(y)
            elif head is not None:
                y = torch.where(in_fp8[t][:, None], mx_fp8(y), y)
            out.index_add_(0, t, y)
        mine, n = slice(first[self.rank], first[self.rank + 1]), tokens[self.rank]
        host = out.cpu()
        if host.numel():
            dist.all_reduce(host)
        moves = None
        if most:
            # a token with one row here has nothing to merge
            here = (joins & (ids // self.epr == self.rank)).sum(1, keepdim=True)
            send = torch.where(here > 1, mx_fp8(total) - each, 0.0).cpu()
            moves = torch.empty((self.world * n, send.shape[1]))
            if send.numel():
                dist.all_to_all_single(moves, send, [n] * self.world, list(tokens))
            moves = moves.view(self.world, n, send.shape[1]).cuda()
        return host[mine].cuda(), moves


class SharedExpert:
    """The layer's shared expert (``--case shared``), the same on every rank: random fp32 weights in ``fmt``
    (:data:`SH_FMTS`: MXFP8 1x32, FP8 with 32x32 or 128x128 block scales, MXFP4; ``packed`` for the op); a call is the
    framework's dense path in torch."""

    def __init__(self, seed=0, fmt="mxfp8"):
        H, si = NET["hidden"], NET["inter"]
        self.block, self.group, self.fp4 = SH_FMTS[fmt]
        g = torch.Generator(device="cuda").manual_seed(seed + 77)
        w1 = torch.randn((2 * si, H), device="cuda", generator=g) * H**-0.25
        w2 = torch.randn((H, si), device="cuda", generator=g) * si**-0.25
        # the columns SH_ONLY's wide x values meet
        w1.view(2 * si, H // 128, 128)[:, :, :32] = 0.0
        if self.fp4:
            (q1, s1, self.d1), (q2, s2, self.d2) = mx_fp4(w1), mx_fp4(w2)
        elif self.block > 1:
            (q1, s1, self.d1), (q2, s2, self.d2) = (
                fp8_blocks(w, self.block) for w in (w1, w2)
            )
        else:
            (q1, s1, self.d1), (q2, s2, self.d2) = mx_fp8_w(w1), mx_fp8_w(w2)
        self.packed = preshuffle_shared_weights(q1, s1, q2, s2)

    def __call__(self, x):
        """bf16 ``[T, hidden]``: ``x`` through the format's quant, GEMM1 in fp32 -> bf16 gate / up, the activation
        (swigluoai, or AITER's clamped SiLU-mul with the clamped gate in BF16) -> bf16 -> the quant, GEMM2 in fp32 ->
        bf16."""
        si, lim = NET["inter"], NET["swiglu_limit"]
        h = (sh_quant(x.float(), self.group, self.fp4) @ self.d1.T).bfloat16().float()
        gate, up = h[:, :si].clamp(max=lim), h[:, si:].clamp(-lim, lim)
        if NET["act"] == "swigluoai":
            a = gate * torch.sigmoid(NET["swiglu_alpha"] * gate) * (up + 1.0)
        else:
            gate = gate.bfloat16().float()
            a = gate * torch.sigmoid(gate) * up
        return (
            sh_quant(a.bfloat16().float(), self.group, self.fp4) @ self.d2.T
        ).bfloat16()


class SharedExpert2:
    """K3's shared expert (``--case shared2``), the same on every rank: row-major BF16 weights on the full hidden states
    (``packed`` for the op); a call is the framework's dense path in torch."""

    def __init__(self, seed=0):
        H, si = SHARED2
        g = torch.Generator(device="cuda").manual_seed(seed + 77)
        w1 = torch.randn((2 * si, H), device="cuda", generator=g) * 0.024
        w2 = torch.randn((H, si), device="cuda", generator=g) * 0.024
        w1[::16] *= 8  # some gates and ups far into tanh's flat part
        w1, w2 = w1.bfloat16(), w2.bfloat16()
        self.packed = preshuffle_shared_weights(w1, None, w2, None)
        self.d1, self.d2 = w1.float(), w2.float()

    def inputs(self, src, tokens, salt):
        g = torch.Generator(device="cuda").manual_seed(104729 * salt + src)
        return torch.randn((tokens, SHARED2[0]), device="cuda", generator=g).bfloat16()

    def __call__(self, x):
        """fp32 values of the bf16 rows: GEMM1 in fp32 -> bf16 gate / up, situv2 -> bf16, GEMM2 in fp32 -> bf16."""
        b, lb = NET["situ_betas"]
        out = []
        for part in x.split(512):
            gate, up = (part.float() @ self.d1.T).bfloat16().float().chunk(2, 1)
            a = (
                b
                * torch.tanh(gate / b)
                * torch.sigmoid(gate)
                * lb
                * torch.tanh(up / lb)
            )
            out.append((a.bfloat16().float() @ self.d2.T).bfloat16().float())
        return torch.cat(out) if out else torch.zeros_like(x).float()


def _with_shared(ref, shared):
    """``ref`` plus the shared expert's bf16 rows as the op adds them: bf16(f32(bf16(routed)) + f32(shared))."""
    if shared is None:
        return ref
    return (ref.bfloat16().float() + shared.float()).bfloat16().float()


def check(out, ref, tol=ROW_TOL, bf16_ref=None, l2=None):
    """(ok, rows over their tolerance, worst row rel. error, relL2, worst row error / its tolerance) of this
    rank's output. A reference row of zeros (a token of only ``-1`` ids) must come back as zeros. ``l2``: a
    limit on relL2 against ``ref`` too (``L2_TOL`` on the small path and with FP8 rows, as the bench; ``B16_L2_TOL``
    on the big path with BF16 rows).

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


def _verify(op, model, out, tokens, salt, kind="uniform", max_tokens=None, shared=None):
    """:func:`check` of ``out`` against the reference of the path the call took and its return rows (a small call with
    FP8 rows: the closer of the BF16-row and the call's own mixed reference that passes). ``shared``: this rank's
    shared-expert rows, added to every reference (:func:`_with_shared`; not with merged FP8 rows).
    """
    b16 = getattr(op, "comb_rows", "fp8") == "bf16"
    if not _is_small(op, max_tokens):
        if not b16:
            if op._mg is None:
                ref = model.reference(tokens, salt, kind)
            else:
                ref = model.merged_reference(out, tokens, salt, kind, op._mg[0])
            return check(out, _with_shared(ref, shared), ROW_TOL, l2=L2_TOL)
        top = all(NET[k] == v for k, v in MAX_TOKENS_NET.items())
        tol = ROW_TOL if top else B16_ROW_TOL
        ref = _with_shared(model.reference(tokens, salt, kind, rows="bf16"), shared)
        return check(out, ref, tol, l2=B16_L2_TOL)
    rb = _with_shared(model.reference(tokens, salt, kind, rows="bf16"), shared)
    r = check(out, rb, SMALL_ROW_TOL, l2=L2_TOL)
    f8 = _fp8_senders(op, model, tokens, salt, kind)
    if f8:
        ref = model.reference(tokens, salt, kind, rows="bf16", fp8_from=f8)
        m = check(out, _with_shared(ref, shared), SMALL_ROW_TOL, rb, L2_TOL)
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


def _hints(tokens):
    """The ``max_tokens`` a call is made with, in turn: none, and the largest count if the ranks' differ."""
    return (None,) if len(set(tokens)) == 1 else (None, max(tokens))


def case_skew(op, model, world, tokens=None):
    """Back-to-back calls with no host sync between them, a different token count on
    every rank, each input without and with ``max_tokens``, and a different rank late by ~10 ms on each call.
    """
    tokens = tokens or [max(1, 2048 - 211 * r) for r in range(world)]
    ins = [model.inputs(model.rank, tokens[model.rank], salt=200 + j) for j in range(4)]
    plan = [(j, mt) for j in range(len(ins)) for mt in _hints(tokens)]
    torch.cuda.synchronize()
    dist.barrier()
    outs = []
    for i, (j, mt) in enumerate(plan):
        x, ids, wts = ins[j]
        if i % world == model.rank:
            torch.cuda._sleep(20_000_000)
        outs.append(op(x, wts, ids, max_tokens=mt).clone())
    torch.cuda.synchronize()
    res = [
        _verify(op, model, o, tokens, 200 + j, max_tokens=mt)
        for o, (j, mt) in zip(outs, plan)
    ]
    return {
        "ok": all(r[0] for r in res),
        "checks": [[mt, *r[1:]] for r, (_, mt) in zip(res, plan)],
    }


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
    landed), the others at ``EDGE_SMALL``, where a rank sorts nothing: its last workgroup writes every expert the
    chunks of the whole run, 64 experts a round. The words, zeroed before the call, must hold that. ``stale``: the
    same call after one of ``m_max`` tokens on every rank, whose larger words would keep a rank with a stale one
    waiting for good, so only if ``need`` passed. ``full``: back-to-back calls at ``EDGE_FULL``.
    """
    a, rank, checks, ok = op.prep.arena, model.rank, [], True
    shape = (a.npes, a.experts_per_rank)
    words = from_gpu_ptr(op.prep.mem.ptr + a.off_need, shape, torch.int32)
    for salt, big in ((900, world // 2), (901, world - 1)):
        ts = [EDGE_SMALL[r % len(EDGE_SMALL)] for r in range(world)]
        ts[big] = EDGE_BIG
        x, ids, wts = model.inputs(rank, ts[rank], salt)
        words.zero_()
        torch.cuda.synchronize()
        dist.barrier()
        out = op(x, wts, ids, max_tokens=EDGE_BIG).clone()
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
    out = op(x, wts, ids, max_tokens=EDGE_BIG).clone()
    r = _verify(op, model, out, ts, 911)
    res["stale"] = {"ok": r[0], "checks": [ts[rank], *r[1:]]}
    res["full"] = case_skew(op, model, world, list(EDGE_FULL[:world]))
    return res


def case_routes(op, model, world, routes=None):
    """Every route on rank 0's experts (rank 0 receives every row: P2P fallback rows), ``-1`` ids,
    and the last rank with no tokens, also with ``max_tokens`` (``routes``: (kind, tokens per rank) pairs).
    """
    routes = routes or (
        ("hot", [2048] * world),
        ("minus1", [1024] * world),
        ("uniform", [1024] * (world - 1) + [0]),
    )
    checks, ok = [], True
    for i, (kind, tokens) in enumerate(routes):
        x, ids, wts = model.inputs(model.rank, tokens[model.rank], 300 + i, kind)
        for mt in _hints(tokens):
            out = op(x, wts, ids, max_tokens=mt).clone()
            r = _verify(op, model, out, tokens, 300 + i, kind, max_tokens=mt)
            checks.append([kind, tokens[model.rank], mt, *r[1:]])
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


def case_layers(op, model, model_b, world, m=1024, canary=0):
    """An instance with no bound weights serving two layers (``expert_weights=`` per call), the
    second into a caller-owned ``out=``, then layer A again. ``canary`` > 0: ``out=`` is the
    head of a NaN buffer ``canary`` rows longer, whose tail must stay NaN."""
    checks, ok = [], True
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
    op.comm.barrier()
    return {"ok": ok, "checks": checks}


def _not_in_slot_order(op, model, m, salt):
    """Tokens whose output is not the f32 sum of their rows in slot order. Slots 0 and 2 name one expert with weights 1 and
    -1 and the others are tiny, so another order gives other bits; a call with one slot's ids alone gives its row.
    """
    x, ids, wts = model.inputs(model.rank, m, salt)
    ids[:, 2] = ids[:, 0]
    wts = torch.full_like(wts, 2.0**-30)
    wts[:, 0], wts[:, 2] = 1.0, -1.0
    total = torch.zeros(x.shape, dtype=torch.float32, device="cuda")
    for k in range(ids.shape[1]):
        one = torch.full_like(ids, -1)
        one[:, k] = ids[:, k]
        total += op(x, wts, one).float()
    out = op(x, wts, ids)
    differs = out.view(torch.int16) != total.bfloat16().view(torch.int16)
    return int(differs.any(1).sum())


def case_p2p(comm, model, world, m_max):
    """A return send buffer too small for every row (``send_slack=0.25``): the rows past it take
    the P2P fallback (CU stores into the token owner's ``comb_inp``) and are summed in their slots.
    """
    with _make(comm, m_max, expert_weights=model.packed, send_slack=0.25) as op:
        m = m_max
        x, ids, wts = model.inputs(model.rank, m, salt=500)
        out = op(x, wts, ids).clone()
        r = _verify(op, model, out, [m] * world, salt=500)
        wrong = _not_in_slot_order(op, model, m, salt=501)
        st = op.stats()
        torch.cuda.synchronize()
        comm.barrier()
    return {
        "ok": r[0] and wrong == 0,
        "checks": [m, wrong, *r[1:]],
        "rows": st["p2p_rows"],
        "misplaced": st["misplaced_rows"],
    }


def case_big(op, model, world):
    """Above 4096 tokens per rank and a count that is not a power of two."""
    checks, ok = [], True
    for i, m in enumerate((8192, 5000)):
        x, ids, wts = model.inputs(model.rank, m, salt=600 + i)
        out = op(x, wts, ids, expert_weights=model.packed).clone()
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


def _make(comm, m_max, **kw):
    """An op of the ``--net`` with ``kw`` on top."""
    return MegaMoeOp(
        comm, experts=NET["experts"], topk=NET["topk"], hidden=NET["hidden"], inter=NET["inter"],
        m_max=m_max, swiglu_limit=NET["swiglu_limit"], **{**_op_kw(), **kw},
    )  # fmt: skip


def _merge(rows, ids, epr, rank, most):
    """The output of a merging call from its bf16 rows ``[T, K, H]``: per token and other rank the highest expert's row
    is ``bf16`` of the f32 sum with the rows of the next lower ones (at most ``most``, from the lowest), and the
    rows left are summed in f32 in slot order."""
    alone, above = merge_marks(ids, epr, rank)
    d, t = ids // epr, torch.arange(len(ids), device=ids.device)
    out = torch.zeros_like(rows[:, 0], dtype=torch.float32)
    for k in range(ids.shape[1]):
        r, top = rows[:, k].float(), ~alone[:, k] & (above[:, k] == 0)
        for j in range(most, 0, -1):
            m = top[:, None] & (d == d[:, k : k + 1]) & (above == j)
            r = torch.where(
                m.any(1)[:, None], r + rows[t, m.int().argmax(1)].float(), r
            )
        r = torch.where(top[:, None], r.bfloat16().float(), r)
        left = alone[:, k] | (above[:, k] == 0) | (above[:, k] > most)
        out = torch.where(((ids[:, k] >= 0) & left)[:, None], out + r, out)
    return out.bfloat16()


def case_merged(comm, model, world, rows):
    """Merged return rows with a repeated expert id in every third token, which merges nothing. An uneven call that
    merges, against the reference. ``bf16`` rows: one input at a ``max_tokens`` below the threshold and at
    ``m_max``, each bit for bit :func:`_merge` of the call's rows, which calls with one slot's ids give. ``fp8`` rows:
    the first tokens of the uneven call (every rank merges) against the same tokens in an even one (none does): the
    outputs of the tokens that merge differ, and no others."""
    b16, rank, K = rows == "bf16", model.rank, NET["topk"]
    ts = list(SPREAD[:world]) if b16 else list(MERGED_FP8)
    res = {}
    with _make(comm, max(4096, *ts), expert_weights=model.packed, comb_rows=rows) as op:
        if op._mg is None:  # merging needs uncached windows
            off = {"ok": True, "checks": "this op merges no rows"}
            return {"merged": off, "merge_rule": off}

        def call(x, ids, wts, mt):
            return op(x, wts, ids, max_tokens=mt).clone()

        def bits(y):
            return y.view(torch.int16)

        most, start = op._mg[:2]
        x, ids, wts = model.inputs(rank, ts[rank], 1400, "repeat")
        out = call(x, ids, wts, max(ts))
        r = _verify(op, model, out, ts, 1400, "repeat", max_tokens=max(ts))
        res["merged"] = {"ok": r[0], "checks": [ts[rank], *r[1:]]}
        if b16:
            m = start - 1
            x, ids, wts = model.inputs(rank, m, 1401, "repeat")
            none, slot = torch.full_like(ids, -1), torch.arange(K, device="cuda")
            y = [call(x, torch.where(slot == k, ids, none), wts, m) for k in range(K)]
            y = torch.stack(y, 1)
            got = [call(x, ids, wts, mt) for mt in (m, op.m_max)]
            want = [_merge(y, ids, model.epr, rank, j) for j in (0, most)]
            bad = [int((bits(g) != bits(w)).any(1).sum()) for g, w in zip(got, want)]
            moved = int((bits(want[0]) != bits(want[1])).any(1).sum())
            res["merge_rule"] = {
                "ok": not any(bad) and moved > 0,
                "checks": [m, bad, moved],
            }
        else:
            n = min(t for t in ts if t)
            if ts[rank]:
                x, ids, wts = x[:n], ids[:n], wts[:n]
            else:
                x, ids, wts = model.inputs(rank, n, 1401, "repeat")
            even = call(x, ids, wts, n)
            alone, above = merge_marks(ids, model.epr, rank)
            merges = (~alone & (above > 0)).any(1)
            moved = (bits(even) != bits(out[:n])).any(1) if ts[rank] else merges
            bad = [int((moved & ~merges).sum()), int((merges & ~moved).sum())]
            res["merge_rule"] = {
                "ok": not any(bad),
                "checks": [n, bad, int(merges.sum())],
            }
        torch.cuda.synchronize()
        comm.barrier()
    return res


def case_spread(comm, model, world, rows):
    """zipf routing: a rank with a hot expert runs its tiles from every source in turn. An even and an uneven call, and one
    where only the ranks with the most tokens run the build that spreads: against the reference, and bit for bit the same
    calls without it. Then the same with a return send buffer too small for every row.
    """
    rank, epr, checks, ok = model.rank, model.epr, [], True
    uneven, steps = list(SPREAD[:world]), [4096 >> (r % 4) for r in range(world)]
    for kw in ({}, {"send_slack": 0.25}):
        with _make(comm, 4096, expert_weights=model.packed, comb_rows=rows, **kw) as op:
            start = op._spread_from
            for salt, ts, at in (
                (1500, [4096] * world, start),
                (1501, uneven, start),
                (1502, steps, 4096),
            ):
                x, ids, wts = model.inputs(rank, ts[rank], salt, "zipf")
                op._spread_from = at
                out = op(x, wts, ids, max_tokens=4096).clone()
                key = op._key(ts[rank], 4096)
                op._spread_from = 1 << 30
                plain = op(x, wts, ids, max_tokens=4096).clone()
                spreads = key != op._key(ts[rank], 4096)
                op._spread_from = start
                r = _verify(op, model, out, ts, salt, "zipf", max_tokens=4096)
                same = torch.equal(out.view(torch.int16), plain.view(torch.int16))
                mine = [model.inputs(s, ts[s], salt, "zipf")[1] for s in range(world)]
                mine = torch.cat([i[(i >= 0) & (i // epr == rank)] % epr for i in mine])
                tiles = -(-torch.bincount(mine, minlength=epr) // 128)
                hot = tiles >= dispatch_mod.HOT_TILES
                hot &= tiles * epr >= 3 * tiles.sum()
                n = [int(spreads), int(hot.sum()), op.stats()["p2p_rows"]]
                n = torch.tensor(n)
                dist.all_reduce(n)
                n_spread, n_hot, past = n.tolist()
                checks.append([ts[rank], same, n_spread, n_hot, past, *r[1:]])
                ok &= r[0] and same and n_hot > 0 and (past > 0 or not kw)
                ok &= n_spread == (ts.count(4096) if at == 4096 else world)
    return {"ok": ok, "checks": checks}


def _warm_keys(op):
    """The big path's keys of the calls ``op.warmup()`` makes; nothing is compiled or launched."""
    keys, run = set(), op_mod._run_compiled
    op._build = lambda key, *_: keys.add(key) or op_mod._Build(None, None)
    op._gemm1_args = lambda *_: (None, [])
    if op._small is not None:
        op._small._launcher = op._small._run = lambda *_: None
    op_mod._run_compiled = lambda *_: None
    try:
        op.warmup()
    finally:
        op_mod._run_compiled = run
    return keys


def _call_keys(op):
    """``{key: (T, max_tokens)}`` of big-path calls of at most one pass: every T without ``max_tokens``, and with it T
    and ``max_tokens`` around every change of the build and on a grid."""
    lo = 1 if op._small is None else op._small_top + 1
    top, load = min(op.m_max, op.max_tok), op._load16
    bare, even = zip(*((op._key(t), op._key(t, t)) for t in range(top + 1)))
    edges = [
        t for t in range(1, top + 1) if (bare[t], even[t]) != (bare[t - 1], even[t - 1])
    ]
    keys = {}
    for t, k in enumerate(bare):
        keys.setdefault(k, (t, None))
    hints = {lo, top - 1, top, *range(lo, top, 61)}
    hints |= {m + d for e in edges for m in (e, e * 16 // load) for d in (-1, 0, 1, 2)}
    for m in sorted(m for m in hints if lo <= m <= top):
        ts = {0, 1, m - 1, m, *range(0, m, m // 20 + 1)}
        ts |= {t + d for t in (m * load // 16, *edges) for d in (-1, 0, 1)}
        for t in ts:
            if 0 <= t <= m:
                keys.setdefault(op._key(t, m), (t, m))
    return keys


def case_keys(comm, world):
    """Per layout with schedule tables, row type and :data:`KEY_INSTANCES`: the big-path calls (:func:`_call_keys`)
    whose build ``warmup()`` does not make."""
    out = {}
    for name in KEY_NETS[world]:
        NET.update(NETS[name])
        H, inter, epr = NET["hidden"], NET["inter"], NET["experts"] // world
        n = epr * H * inter
        w = MegaMoeWeights(
            *(torch.empty(b, dtype=torch.uint8, device="cuda") for b in (n, n // 16, n // 2, n // 32))
        )  # fmt: skip
        for rows in ("bf16", "fp8"):
            for m_max, small in KEY_INSTANCES:
                with _make(
                    comm, m_max, small=small, comb_rows=rows, expert_weights=w
                ) as op:
                    warm = _warm_keys(op)
                    calls = _call_keys(op) if comm.rank == 0 else {}
                    miss = [c for k, c in calls.items() if k not in warm]
                    out[f"{name}/{rows}/{m_max}/{small}"] = [
                        len(warm),
                        len(calls),
                        miss[:8],
                    ]
        del w
    return {"ok": not any(v[2] for v in out.values()), "checks": out}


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
        "shared_hidden_other_shape": dict(shared_hidden=SHARED2[0], shared_inter=SHARED2[1]),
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
        k3_sh2 = dict(zip(("shared_hidden", "shared_inter"), SHARED2))
        for name, kw in {
            "k3": {},
            "k3_ep4": dict(experts=224 * world),
            "k3_small": dict(small=256),
            "k3_small_wrong_act": dict(
                small=256, situ_beta=None, situ_linear_beta=None, **oai
            ),
            # the shared expert is on the full hidden states: a second output, both sizes given
            "k3_shared": dict(shared_inter=3072),
            "k3_shared_inter_alone": dict(shared_inter=SHARED2[1]),
            "k3_shared_hidden_alone": dict(shared_hidden=SHARED2[0]),
            "k3_shared_hidden_latent": dict(shared_hidden=3584, shared_inter=3072),
            "k3_shared_hidden_swigluoai": dict(
                k3_sh2, situ_beta=None, situ_linear_beta=None, **oai
            ),
            "k3_shared_hidden": k3_sh2,
        }.items():
            out[name] = _outcome(lambda: MegaMoeOp(comm, **{**k3, **kw}).close())
    # ranks that disagree must raise on every rank, whatever the setting sizes
    r0 = comm.rank == 0
    for name, kw in {
        "ranks_differ_comb_rows": dict(comb_rows="fp8" if r0 else "bf16"),
        "ranks_differ_m_max": dict(m_max=256 if r0 else 1024),
        **(
            {
                "ranks_differ_shared_hidden": {**k3, **(k3_sh2 if r0 else {})},
                # both run passes of 4096 tokens
                "ranks_differ_m_max_same_pass": dict(k3, m_max=4096 if r0 else 8192),
            }
            if world == 8
            else {}
        ),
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


def case_mixed_graph(op, model, world, warm):
    """One CUDA graph of [small (1-3 tokens a rank, hinted), big (1024)], captured with no
    earlier call (without ``warm``: after one of each), each into its own ``out=`` allocated inside the capture,
    replayed twice with fresh inputs."""
    st, bt = [1 + r % 3 for r in range(world)], [1024] * world
    ins = [(t, hint, salt, *model.inputs(model.rank, t[model.rank], salt))
           for t, hint, salt in ((st, max(st), 1100), (bt, None, 1110))]  # fmt: skip
    if not warm:
        for _, hint, _, x, ids, wts in ins:
            op(x, wts, ids, max_tokens=hint)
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


def _sh_how(op, tokens, small, dense_given, fp4=False):
    """What a rank's ``tokens`` rows ran: ``dense`` (``shared_dense``; the op's rule: ``dense_rows`` on the small path,
    a dense GEMM1 K split other than 1 on the big one; MXFP4 weights always fuse), ``fused``, or ``-`` (no rows).
    """
    from mori.ops.mega_moe._vendor.small.shared_expert import shared_split

    if not tokens:
        return "-"
    if small:
        dense = op._small.dense_rows(tokens, fp4)
    else:
        ks = 1 if fp4 else shared_split(tokens, op.hidden, op.shared_inter, op._sh_key)
        dense = ks not in (None, 1)
    return "dense" if dense_given and dense else "fused"


def case_shared(op, model, world, sh):
    """Shared-expert mode: ``SH_SMALL`` (hinted: the small path), ``SH_BIG`` and the ``SH_UNEVEN`` calls, each without
    and with ``shared_dense=sh`` (a rank whose rows take dense kernels runs routed-only plus ``sh``, the others fuse,
    within one call), back to back with no host sync, a rank late by ~10 ms where the path changes; then one graph of
    a small and a big call with ``shared_dense=``, each into an ``out=`` allocated inside the capture, replayed twice
    with fresh inputs. A check's ``dense`` / ``fused``: what this rank's rows ran (``-``: none).
    """
    rank = model.rank
    counts = [[t] * world for t in SH_SMALL + SH_BIG] + [
        list(u[:world]) for u in SH_UNEVEN
    ]
    plan = [(t, sd) for sd in (False, True) for t in counts]
    ins = [model.inputs(rank, t[rank], 1300 + j) for j, (t, _) in enumerate(plan)]
    torch.cuda.synchronize()
    dist.barrier()
    outs, turns = [], (len(SH_SMALL), len(counts) - 2, len(counts))
    for j, ((x, ids, wts), (t, sd)) in enumerate(zip(ins, plan)):
        if j in turns and j % world == rank:
            torch.cuda._sleep(20_000_000)
        dense = sh if sd else None
        outs.append(op(x, wts, ids, max_tokens=max(t), shared_dense=dense).clone())
    torch.cuda.synchronize()
    checks, ok = [], True
    for j, (o, (x, _, _), (t, sd)) in enumerate(zip(outs, ins, plan)):
        small = _is_small(op, max(t))
        r = _verify(op, model, o, t, 1300 + j, max_tokens=max(t), shared=sh(x))
        how = _sh_how(op, t[rank], small, sd, sh.fp4)
        checks.append([t[rank], max(t), "small" if small else "big", sd, how, *r[1:]])
        ok &= r[0]
    # the graph: counts the calls above built, run once more before the capture
    st = [(1, 17, 2, 64)[r % 4] for r in range(world)]
    calls = [
        (t, 1400 + 10 * i, *model.inputs(rank, t[rank], 1400 + 10 * i))
        for i, t in enumerate((st, [1500] * world))
    ]
    for t, _, x, ids, wts in calls:
        op(x, wts, ids, max_tokens=max(t), shared_dense=sh)
    torch.cuda.synchronize()
    dist.barrier()
    g, outs = torch.cuda.CUDAGraph(), []
    with torch.cuda.graph(g):
        for t, _, x, ids, wts in calls:
            out = torch.empty(
                (t[rank], NET["hidden"]), dtype=torch.bfloat16, device="cuda"
            )
            outs.append(op(x, wts, ids, max_tokens=max(t), out=out, shared_dense=sh))
    for step in (1, 2):
        for (t, salt, x, ids, wts), out in zip(calls, outs):
            nx, nids, nwts = model.inputs(rank, t[rank], salt + step)
            x.copy_(nx), ids.copy_(nids), wts.copy_(nwts)
            out.fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier()
        g.replay()
        torch.cuda.synchronize()
        for (t, salt, x, _, _), out in zip(calls, outs):
            small = _is_small(op, max(t))
            r = _verify(op, model, out, t, salt + step, max_tokens=max(t), shared=sh(x))
            path = "small" if small else "big"
            how = _sh_how(op, t[rank], small, True, sh.fp4)
            checks.append([f"graph/{path}/{salt + step}", t[rank], how, *r[1:]])
            ok &= r[0]
    del g
    # only -1 ids: the output is the shared expert's rows alone, at the big path's BF16-row limits
    for j, t in enumerate(SH_ONLY):
        x, ids, wts = model.inputs(rank, t, 1500 + j)
        x.view(t, -1, 128)[:, :, :32] *= 2.0**SH_WIDE
        ids.fill_(-1)
        o = op(x, wts, ids, max_tokens=t)
        torch.cuda.synchronize()
        r = check(o, sh(x).float(), B16_ROW_TOL, l2=B16_L2_TOL)
        path = "small" if _is_small(op, t) else "big"
        checks.append([f"only/{path}", t, *r[1:]])
        ok &= r[0]
    return {"ok": ok, "checks": checks, "aiter_table": _sh_table(op)}


def _built2(op):
    """The kernels an op with ``shared_hidden`` has built."""
    small = getattr(op._small, "_launchers", {})
    own = getattr(getattr(op, "_sh2", None), "_built", {})
    return sorted(map(repr, (*op._builds, *small, *own)))


def case_shared2(comm, op, model, world, warm):
    """K3's shared expert, a second output, on ``op``: every count of :data:`SH2_SMALL` (and, past the small path's
    capacity, :data:`SH2_BIG`) and the uneven calls, two shared weights in turn, back to back with no host sync, a rank
    late by ~10 ms where the path changes. The routed rows equal a routed-only op's bit for bit, and up to 256 tokens
    pass against the torch reference; the shared rows are within ``SH2_TOL`` of :class:`SharedExpert2`, in the op's
    buffer or in a caller's ``shared_out=`` whose rows past T stay as they were. Then a graph of a small, an uneven and
    (big) a two-pass call, replayed with new inputs. ``warm``: ``warmup()`` first; no call may build a kernel after it.
    """
    rank, H2 = model.rank, SHARED2[0]
    sets = [SharedExpert2(seed) for seed in (0, 1)]
    big = op.m_max > _small_cap(op)
    evens = SH2_SMALL + (SH2_BIG if big else ())
    counts = [[t] * world for t in evens] + [
        list(u[:world]) for u in SH2_UNEVEN[: 3 if big else 1]
    ]
    if warm:
        op.warmup()
    built = _built2(op)
    checks, ok = [], True

    def weights(j):
        return model.packed._replace(shared=sets[j % 2].packed)

    def judge(name, t, y, z, r, x2, j):
        nonlocal ok
        same = torch.equal(y.view(torch.int16), r.view(torch.int16))
        few = SH2_TOL[0] * (1 if t[rank] >= SH2_FEW else 3)
        c = check(z, sets[j % 2](x2), tol=SH2_TOL[1], l2=few)
        checks.append([name, t[rank], same, *c[1:]])
        ok &= same and c[0]

    ins = []
    for j, t in enumerate(counts):
        n = t[rank]
        ins.append(
            (*model.inputs(rank, n, 1500 + j), sets[0].inputs(rank, n, 1500 + j))
        )
    torch.cuda.synchronize()
    dist.barrier()
    outs, guards = [], []
    for j, ((x, ids, wts, x2), t) in enumerate(zip(ins, counts)):
        if j in (len(SH2_SMALL), len(evens)) and j % world == rank:
            torch.cuda._sleep(20_000_000)
        kw = {}
        if j % 2:
            guards.append(
                torch.full(
                    (t[rank] + 4, H2), float("nan"), dtype=torch.bfloat16, device="cuda"
                )
            )
            kw["shared_out"] = guards[-1][: t[rank]]
        y, z = op(
            x, wts, ids, max_tokens=max(t), expert_weights=weights(j), shared_x=x2, **kw
        )
        outs.append((y.clone(), z if kw else z.clone()))
    torch.cuda.synchronize()
    ok &= all(bool(g[-4:].isnan().all()) for g in guards)
    # the graph, captured after warmup() or one call of each
    gts = [[(1, 17, 0, 64)[r % 4] for r in range(world)], list(SH2_UNEVEN[0][:world])]
    gts += [list(SH2_UNEVEN[2][:world])] if big else []
    calls = []
    for i, t in enumerate(gts):
        n = t[rank]
        o = (
            torch.empty((n, NET["hidden"]), dtype=torch.bfloat16, device="cuda"),
            torch.empty((n, H2), dtype=torch.bfloat16, device="cuda"),
        )
        calls.append(
            (
                t,
                1600 + 10 * i,
                *model.inputs(rank, n, 1600 + 10 * i),
                sets[0].inputs(rank, n, 1600 + 10 * i),
                *o,
            )
        )

    def run():
        for i, (t, _, x, ids, wts, x2, o, o2) in enumerate(calls):
            op(
                x,
                wts,
                ids,
                max_tokens=max(t),
                expert_weights=weights(i),
                out=o,
                shared_x=x2,
                shared_out=o2,
            )

    if not warm:
        run()
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    done = []
    for step in (1, 2):
        for t, salt, x, ids, wts, x2, o, o2 in calls:
            for dst, src in zip(
                (x, ids, wts, x2),
                (
                    *model.inputs(rank, t[rank], salt + step),
                    sets[0].inputs(rank, t[rank], salt + step),
                ),
            ):
                dst.copy_(src)
            o.fill_(float("nan")), o2.fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier()
        g.replay()
        torch.cuda.synchronize()
        done.append([(o.clone(), o2.clone()) for *_, o, o2 in calls])
    del g
    new = [b for b in _built2(op) if b not in built] if warm else []
    refuse = _shared2_refusals(op, model, weights(0))
    # the routed-only op on the same inputs
    with _make(comm, op.m_max, small=_small_cap(op), expert_weights=model.packed) as ro:
        for j, ((x, ids, wts, x2), t, (y, z)) in enumerate(zip(ins, counts, outs)):
            judge("call", t, y, z, ro(x, wts, ids, max_tokens=max(t)), x2, j)
            if max(t) <= 256:
                r = _verify(ro, model, y, t, 1500 + j, max_tokens=max(t))
                checks.append(["routed", t[rank], *r])
                ok &= r[0]
        for step, res in zip((1, 2), done):
            for i, ((t, salt, *_), (y, z)) in enumerate(zip(calls, res)):
                x, ids, wts = model.inputs(rank, t[rank], salt + step)
                r = ro(x, wts, ids, max_tokens=max(t))
                judge(
                    f"graph/{step}",
                    t,
                    y,
                    z,
                    r,
                    sets[0].inputs(rank, t[rank], salt + step),
                    i,
                )
    return {
        "shared2": {"ok": ok, "checks": checks},
        "warmup": {"ok": not new, "builds": len(built), "new": new[:4]},
        "refusals": refuse,
    }


def _shared2_refusals(op, model, w):
    """What a call of an op with ``shared_hidden`` refuses, on every rank before any launch."""
    n = 16
    x, ids, wts = model.inputs(model.rank, n, 1700)
    x2 = torch.zeros((n, SHARED2[0]), dtype=torch.bfloat16, device="cuda")
    bad = {
        "no_shared_x": {},
        "shared_x_fp32": dict(shared_x=x2.float()),
        "shared_x_rows": dict(shared_x=x2[1:]),
        "shared_x_hidden": dict(shared_x=x2[:, : NET["hidden"]].contiguous()),
        "shared_x_strided": dict(shared_x=x2.repeat(1, 2)[:, : SHARED2[0]]),
        "shared_x_cpu": dict(shared_x=x2.cpu()),
        "shared_out_fp32": dict(shared_x=x2, shared_out=x2.float()),
        "shared_out_rows": dict(shared_x=x2, shared_out=x2[1:]),
        "weights_without_shared": dict(shared_x=x2, expert_weights=model.packed),
    }
    return {
        k: _outcome(
            lambda: op(x, wts, ids, **{"expert_weights": w, "max_tokens": n, **kw})
        )
        for k, kw in bad.items()
    }


def _sh_table(op) -> bool:
    """Whether the dense GEMM1 K split follows aiter's table (aiter importable); without it the split is 1."""
    from mori.ops.mega_moe._vendor.small.shared_expert import shared_split

    return shared_split(1, op.hidden, op.shared_inter, op._sh_key) is not None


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
            "reject",
            "small",
            "fp8rows",
            "mixed",
            "passes",
            "merged",
            "spread",
            "keys",
            "shared",
            "shared2",
        ),
        required=True,
    )
    p.add_argument(
        "--net",
        choices=tuple(NETS),
        default="flash",
        help="flash: V4-Flash with 64 experts; m3: MiniMax M3 (the small path's shape); v4flash: V4.1-Flash with "
        "384 experts; v4pro: V4 Pro; k3: Kimi K3's routed experts",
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
    p.add_argument(
        "--no-warmup",
        action="store_true",
        help="mixed, shared2: no warmup() (it compiles many times the builds the calls use)",
    )
    p.add_argument(
        "--m-max",
        type=int,
        default=512,
        help="shared2: 512 (the small path) or 8192 (both paths, a small cap of 512)",
    )
    p.add_argument(
        "--shared-fmt",
        choices=("mxfp4",),
        default=None,
        help="shared: MiniMax M3's MXFP4 shared weights (default: the net's, SH_NET_FMT)",
    )
    args = p.parse_args()
    if args.case == "shared" and args.comb_rows == "fp8":
        p.error("--case shared checks BF16 rows (merged FP8 rows move the routed sum)")
    if args.comb_rows:
        COMB_ROWS["comb_rows"] = args.comb_rows
    NET.update(NETS[args.net])
    if args.case == "shared2" and args.net != "k3":
        p.error("--case shared2 is Kimi K3's shared expert (--net k3)")
    if args.act == "swigluoai":
        NET.update(act="swigluoai", swiglu_alpha=1.702, swiglu_limit=7.0)
    elif args.act == "silu":
        NET.update(act="silu")
    rank, world, uid = _setup()
    small = args.case in ("small", "fp8rows", "mixed", "shared", "shared2")
    # K3 with bf16 rows: case all's launch also runs case_edges, and case_big on an instance of two passes
    k3 = args.case == "all" and args.net == "k3" and args.comb_rows != "fp8"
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
        "shared": MIXED_M_MAX,
        "shared2": args.m_max,
    }.get(args.case, max(M_PLAN))
    if args.case == "max_tokens":
        NET.update(MAX_TOKENS_NET)
    # mixed: an explicit cap (auto is off above m_max 512); small: auto
    skw = dict(small=MIXED_CAP) if args.case in ("mixed", "shared", "shared2") else {}
    if args.case == "shared":
        skw["shared_inter"] = NET["inter"]

    def vmm_for(m, **kw):
        return MegaMoeOp.vmm_bytes_for(
            world,
            experts=NET["experts"],
            topk=NET["topk"],
            hidden=NET["hidden"],
            m_max=m,
            **{**skw, **COMB_ROWS, **kw},
        )

    vmm = vmm_for(m_max)
    if args.case == "shared2":
        vmm *= 2  # and the routed-only op beside it
    if args.case == "all":
        # its later ops: a new one's device communicator can split the hole of a closed one's largest window
        later = [vmm_for(2 * m_max)] if k3 else []
        later += [vmm_for(max(MERGED_FP8), comb_rows="fp8")] if world == 4 else []
        vmm = 2 * max([vmm, *later])
    elif args.case == "keys":
        for name in KEY_NETS[world]:
            NET.update(NETS[name])
            for m, cap in KEY_INSTANCES:
                vmm = max(
                    [
                        vmm,
                        *(
                            2 * vmm_for(m, small=cap, comb_rows=r)
                            for r in ("bf16", "fp8")
                        ),
                    ]
                )
    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        if args.case in ("reject", "keys"):
            case = case_reject if args.case == "reject" else case_keys
            results.append((args.case, case(comm, world)))
            return _report(results, rank, world)
        model = Model(rank, world, seed=args.seed)
        if args.case == "merged":
            rows = args.comb_rows or "bf16"
            results.extend(case_merged(comm, model, world, rows).items())
            return _report(results, rank, world)
        if args.case == "spread":
            rows = args.comb_rows or "bf16"
            results.append(("spread", case_spread(comm, model, world, rows)))
            return _report(results, rank, world)
        fmt = args.shared_fmt or SH_NET_FMT.get(args.net)
        sh = SharedExpert(args.seed, fmt) if args.case == "shared" else None
        w = model.packed if sh is None else model.packed._replace(shared=sh.packed)
        if args.case == "shared2":
            w = model.packed._replace(shared=SharedExpert2().packed)
            skw.update(zip(("shared_hidden", "shared_inter"), SHARED2))
        try:
            op = _make(comm, m_max, expert_weights=w, **skw)
        except ValueError as e:
            if not skw:
                raise
            results.append(
                ("path", {"ok": True, "skip": f"small={MIXED_CAP} refused: {e}"})
            )
            return _report(results, rank, world)
        if args.case == "shared2":
            results.append(("path", {"ok": True, "cap": _small_cap(op)}))
            with op:
                res = case_shared2(comm, op, model, world, not args.no_warmup)
            results.extend(res.items())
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
                results.append(("fp8rows", case_fp8_rows(op, model, world, args.seed)))
            elif args.case == "mixed" and small:
                warm = not args.no_warmup
                if warm:
                    op.warmup()
                results.append(("mixed", case_mixed(op, model, world)))
                results.append(
                    ("mixed_graph", case_mixed_graph(op, model, world, warm))
                )
                results.append(("hint_rejects", case_hint_rejects(op, model)))
            elif args.case == "shared" and small:
                results.append(("shared", case_shared(op, model, world, sh)))
            elif args.case == "max_tokens":
                results.append(("max_tokens", case_max_tokens(op, model, world)))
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
                if k3:
                    results.extend(case_edges(op, model, world).items())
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
            with _make(comm, 2 * m_max if k3 else m_max) as op:
                mb = Model(rank, world, seed=1)
                results.append(("layers", case_layers(op, model, mb, world)))
                if k3:
                    results.append(("big", case_big(op, model, world)))
            results.append(("p2p", case_p2p(comm, model, world, m_max)))
            if args.net == "v4flash" and world == 4:
                results.extend(case_merged(comm, model, world, "fp8").items())
        elif args.case == "small" and small:
            with _make(comm, m_max) as op:
                mb = Model(rank, world, seed=1)
                results.append(
                    ("layers", case_layers(op, model, mb, world, m=128, canary=16))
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
