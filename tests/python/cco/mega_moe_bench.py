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
"""MegaMoE bench: timed arms of ``MegaMoeOp`` (and optionally aiter) on one node.

Run with torchrun, one node, world 4 or 8 (any world dividing the experts). Every arm is its own ``MegaMoeOp`` instance; an arm's env vars are set
while it is constructed and during its warm call + graph capture per token count, then restored.
Chain mode (``--chain N``): the graph holds N back-to-back calls, layer l on its own copy of the weights (the
op's ``expert_weights=``, aiter's ``bind_weights``, the dense shared expert's), and the reported time is the
graph's / N: the launch skew between ranks lands on the first call only, as in a model's layer stack.
Timing: one CUDA graph per (arm, T) holding one layer call (N with ``--chain N``); per replay: copy the next pre-generated
input set into the graph's static buffers, synchronize, barrier, event, replay, event; per round
every rank's median over the replays, the slowest rank's median is the round's value; the reported
number is the median over rounds (+ min/max). Arms are interleaved within each round.

Prints one ``RESULT {json}`` per (arm, T) (rank 0), ``CHECK {json}`` per correctness check, and a
final table. ``--check`` checks every arm against the torch reference (the op worker's
``Model.reference``: MX fp8 at the input, the activation output and each weighted expert row) at
every T (eager + a graph replay with fresh inputs), plus one uneven call (one rank at 0 tokens).
A ``MegaMoeOp`` call on the small path, and an aiter arm's call on its small-input route, is checked against
``bf16y`` (BF16 expert rows, per-row 2 %), or in a call where a rank sends FP8 rows (the kernel's rule;
``fp8_ranks`` in the record) also ``mixy`` (those ranks' rows MX fp8, the others BF16; per row 2 % plus twice the
row's own FP8 rounding, and no farther than bf16y: ``check``), a big-path call against ``fp8y`` (8 %; where the op
merges FP8 rows, with the merged rows the output has; with BF16
rows, ``comb_rows="bf16"``: ``bf16y`` at 2 %), aiter's other routes against ``fp8y`` / ``y32``; every check also
needs relL2 <= 2 %, and the closest reference passed decides. ``--rounds 0`` skips timing.

Arm spec: ``--arms "a:comb_rows='fp8';b:"``; an UPPERCASE key is an env var, a lowercase key is a
``MegaMoeOp`` constructor keyword (value parsed as a python literal, e.g. ``_head_rows=128``).
Small path: ``--arms "final:small=0;small:"`` (auto up to m_max 512), ``small=512`` as a keyword;
``small_set=512.g2_pf=1`` sets the small kernel's compile kwargs (``key=v+bucket.key=v``, test only);
``--hint`` passes ``max_tokens`` = the max T over ranks to every op arm (with m_max > cap, the hint is what
selects the small path).
Kimi K3's shared expert (``--net k3 --shared 6144``) is a second output on inputs of its own: ``sh:shared_inter=6144,
shared_hidden=7168`` is the op with both outputs, ``sd:sd=1`` the routed-only op followed by ATOM's dense chain, and
``--aiter-dense 2`` adds that chain to aiter's arms; every check compares both outputs.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import inspect
import json
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from mega_moe_op_worker import merge_marks, with_merges
from mori.cco import Communicator, UniqueId
from mori.ops.mega_moe import MegaMoeOp, preshuffle_weights

try:  # the shared expert's weights (absent from an op without the shared mode)
    from mori.ops.mega_moe import preshuffle_shared_weights as _PSW
except ImportError:
    _PSW = None

NETS = {
    # MiniMax M3: 128 experts top-4, swigluoai (alpha 1.702, limit 7)
    "m3": dict(
        experts=128,
        topk=4,
        hidden=6144,
        inter=3072,
        act="swigluoai",
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    ),
    # DeepSeek V4.1 Flash / V4 Pro
    "flash": dict(
        experts=384,
        topk=6,
        hidden=5120,
        inter=2304,
        act="silu",
        swiglu_alpha=1.702,
        swiglu_limit=10.0,
    ),
    "v4_pro": dict(
        experts=384,
        topk=6,
        hidden=7168,
        inter=3072,
        act="silu",
        swiglu_alpha=1.702,
        swiglu_limit=10.0,
    ),
    # Kimi K3: the routed experts of its latent MoE (hidden 3584), 112 a rank at EP8; no clamp
    "k3": dict(
        experts=896,
        topk=16,
        hidden=3584,
        inter=3072,
        act="situv2",
        swiglu_alpha=1.702,
        situ_betas=(4.0, 25.0),
        swiglu_limit=None,
        # its shared expert (--shared 6144) reads and writes the full hidden states: a second output, BF16 weights
        shared_hidden=7168,
    ),
    # V4 Pro with EPLB at EP8: 384 + 64 redundant experts (56 a rank)
    "v4_pro_eplb": dict(
        experts=448,
        topk=6,
        hidden=7168,
        inter=3072,
        act="silu",
        swiglu_alpha=1.702,
        swiglu_limit=10.0,
    ),
    # experts == world at EP8 (one expert a rank): the epr 1 corner
    # inter above 4096 (GEMM1 keeps tile_n 512 at T <= 2: 2 * inter / 256 > 32 n-tiles)
    "i8k": dict(
        experts=64,
        topk=4,
        hidden=2048,
        inter=8192,
        act="silu",
        swiglu_alpha=1.702,
        swiglu_limit=10.0,
    ),
    "e8": dict(
        experts=8,
        topk=2,
        hidden=2048,
        inter=1024,
        act="silu",
        swiglu_alpha=1.702,
        swiglu_limit=10.0,
    ),
}
ROW_TOL = 0.08  # the op worker's per-row tolerance
SMALL_ROW_TOL = (
    0.02  # the worker's per-row tolerance of a small-path call against bf16y
)
L2_TOL = 0.02  # relL2 gate
N_SETS = 8  # pre-generated input sets rotated per replay
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def log(rank, *a):
    if rank == 0:
        print(*a, flush=True)


# --- MX formats (the op worker's) -----------------------------------------------------------


def mx_fp4(w: torch.Tensor):
    """``[R, K]`` -> (packed e2m1 ``[R, K // 2]``, e8m0 ``[R, K // 32]``, dequantised fp32)."""
    R, K = w.shape
    g = w.float().view(R, K // 32, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-100)
    e = (torch.floor(torch.log2(amax)) - 2).clamp(-127, 127)
    v = g / torch.exp2(e)
    vals = torch.tensor(_E2M1, device=w.device)
    mid = (vals[1:] + vals[:-1]) / 2
    idx = torch.bucketize(v.abs().clamp(max=6.0), mid)
    code = (idx | ((v < 0).to(idx.dtype) << 3)).to(torch.uint8).view(R, K)
    deq = (vals[idx] * torch.sign(v) * torch.exp2(e)).view(R, K)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    return packed, (e + 127).to(torch.uint8).view(R, K // 32), deq


def mx_fp4_act(x: torch.Tensor) -> torch.Tensor:
    """AITER's per_1x32 FP4 quant of ``x``, dequantised (fp32): E8M0 = ceil_pow2(f32(max(amax, 1e-10) * f32(1 / 6))),
    values RNE to E2M1 (a tie to the even code)."""
    shape = x.shape
    g = x.float().reshape(-1, shape[-1] // 32, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    t = (amax * torch.tensor(1.0 / 6.0, dtype=torch.float32)).view(torch.int32).long()
    s = torch.exp2((((t + 0x7FFFFF) >> 23).clamp(max=255) - 127).float())
    v = (g.double() / s.double()).abs()
    vals = torch.tensor(_E2M1, dtype=torch.float64, device=x.device)
    mid = (vals[1:] + vals[:-1]) / 2
    i = torch.bucketize(v, mid)
    i = torch.where(
        (i < 7) & (v == mid[i.clamp(max=6)]) & (i % 2 == 1), i + 1, i
    ).clamp(max=7)
    return (vals[i] * torch.sign(g.double()) * s.double()).float().reshape(shape)


def mx_fp8(x: torch.Tensor, group: int = 32) -> torch.Tensor:
    shape = x.shape
    g = x.reshape(-1, shape[-1] // group, group)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-100)
    s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    return ((g / s).to(torch.float8_e4m3fn).float() * s).reshape(shape)


def mx_fp8_w(w: torch.Tensor):
    """``[R, K]`` -> (E4M3 ``[R, K]``, E8M0 uint8 ``[R, K // 32]``, dequantised fp32): MXFP8 with 1x32 scales."""
    R, K = w.shape
    g = w.float().view(R, K // 32, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-100)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    q = (g / torch.exp2(e)).to(torch.float8_e4m3fn)
    deq = (q.float() * torch.exp2(e)).view(R, K)
    return q.view(R, K), (e + 127).to(torch.uint8).view(R, K // 32), deq


def act_ref(gate, up, act, limit, alpha, betas=None):
    """fp32 activation of the reference (before the MX fp8 rounding of its output)."""
    if act == "situv2":
        # aiter MegaMoEV2 act="situv2": beta * tanh(gate / beta) * sigmoid(gate) * lbeta * tanh(up / lbeta)
        b, lb = betas
        return b * torch.tanh(gate / b) * torch.sigmoid(gate) * lb * torch.tanh(up / lb)
    if act == "silu":
        if limit:
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        return F.silu(gate) * up
    if act == "swigluoai":
        # aiter MegaMoEV2 act="swigluoai": gate = min(gate, limit), up = clamp(up, -limit, limit),
        # out = gate * sigmoid(alpha * gate) * (up + 1)
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        return gate * torch.sigmoid(alpha * gate) * (up + 1.0)
    raise ValueError(act)


# --- model ----------------------------------------------------------------------------------


class SecondOutput:
    """Kimi K3's shared expert reads the full hidden states and is an output of its own: ``x``, the input of the call to
    come (bf16 ``[T, shared_hidden]``), and ``y``, the shared rows an arm's call left.
    """

    x = y = None

    @staticmethod
    def inputs(net, T, rank, salt, n=1):
        """``n`` inputs, one for each of ``make_inputs``'s sets."""
        return [
            torch.randn(
                (T, net["shared_hidden"]),
                device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(
                    15485863 * (salt + i) + rank
                ),
            ).bfloat16()
            for i in range(n)
        ]


class Model:
    """Random experts (the worker's recipe: seed + 1000 + rank per rank's generator). Every rank
    regenerates every rank's experts when the reference is needed, so the reference is local.
    """

    def __init__(self, net, rank, world, seed=0, keep_ref=False):
        H, inter, E = net["hidden"], net["inter"], net["experts"]
        self.net, self.rank, self.world, self.epr = net, rank, world, E // world
        self.w1d, self.w2d = {}, {}
        q1, s1, q2, s2 = [], [], [], []
        for src in range(world):
            if src != rank and not keep_ref:
                continue
            g = torch.Generator(device="cuda").manual_seed(seed + 1000 + src)
            for le in range(self.epr):
                w1 = torch.randn((2 * inter, H), device="cuda", generator=g) * H**-0.25
                w2 = torch.randn((H, inter), device="cuda", generator=g) * inter**-0.25
                a1, b1, c1 = mx_fp4(w1)
                a2, b2, c2 = mx_fp4(w2)
                if src == rank:
                    q1.append(a1), s1.append(b1), q2.append(a2), s2.append(b2)
                if keep_ref:
                    e = src * self.epr + le
                    self.w1d[e], self.w2d[e] = c1.to(torch.bfloat16), c2.to(
                        torch.bfloat16
                    )
                del w1, w2, c1, c2
        # raw (not preshuffled) MX fp4 for the aiter arm
        self.raw = dict(
            w1=torch.stack(q1),
            w1_scale=torch.stack(s1),
            w2=torch.stack(q2),
            w2_scale=torch.stack(s2),
        )
        self.packed = preshuffle_weights(
            torch.stack(q1), torch.cat(s1), torch.stack(q2), torch.cat(s2)
        )
        self.shared = None
        self.sh_obj = None
        # Kimi K3's shared expert (shared_fmt "bf16"): its input and, after a call, its rows (``SecondOutput``)
        self.two = None
        fmt = net.get("shared_fmt", "1x32")
        if net.get("shared_inter") and fmt in ("v41", "pro"):
            # DeepSeek V4: aiter_arm's shared expert (V4.1 Flash 32x32 / V4 Pro 128x128 block-scaled E4M3, seed 5), the
            # same weights for mori's fused op, its dense chain and aiter's arms
            import aiter_arm
            from mori.ops.mega_moe import MegaMoeSharedWeights

            si = int(net["shared_inter"])
            pro = fmt == "pro"
            cls = aiter_arm.ProShared if pro else aiter_arm.SharedIn
            dev = torch.device("cuda", torch.cuda.current_device())
            self.sh_obj = cls(dev, H, si, net["swiglu_limit"], seed=5)
            blk = 128 if pro else 32
            (r1, rs1), (r2, rs2) = self.sh_obj.raw

            def deq(w, sc):
                e = sc.view(torch.uint8).float() - 127.0
                e = e.repeat_interleave(blk, 0).repeat_interleave(blk, 1)
                return w.float() * torch.exp2(e)

            self.shared = dict(
                d1=deq(r1, rs1),
                d2=deq(r2, rs2),
                inter=si,
                fmt=fmt,
                group=blk if pro else 32,
            )
            self.packed_shared = preshuffle_weights(
                torch.stack(q1),
                torch.cat(s1),
                torch.stack(q2),
                torch.cat(s2),
                shared=MegaMoeSharedWeights.from_preshuffled(*self.sh_obj.sets[0]),
            )
        elif net.get("shared_inter") and fmt == "mxfp4":
            # MiniMax M3's MXFP4 checkpoint: E2M1 weights with E8M0 1x32 scales, a power of two in 2^-6 .. 2^6 per
            # 32-group (sums whose K order rounds differently)
            si = int(net["shared_inter"])
            g = torch.Generator(device="cuda").manual_seed(seed + 77)

            def wide(n, k):
                e = torch.randint(
                    -6, 7, (n, k // 32), device="cuda", generator=g
                ).float()
                w = torch.randn((n, k), device="cuda", generator=g) * k**-0.5 / 8
                return w * torch.exp2(e).repeat_interleave(32, 1)

            a1, b1, c1 = mx_fp4(wide(2 * si, H))
            a2, b2, c2 = mx_fp4(wide(H, si))
            self.shared = dict(
                ws1=a1,
                ws1_scale=b1,
                ws2=a2,
                ws2_scale=b2,
                d1=c1,
                d2=c2,
                inter=si,
                fmt="mxfp4",
            )
            self.packed_shared = preshuffle_weights(
                torch.stack(q1),
                torch.cat(s1),
                torch.stack(q2),
                torch.cat(s2),
                shared=_PSW(a1, b1, a2, b2),
            )
        elif net.get("shared_inter") and fmt == "bf16":
            # Kimi K3: BF16 on the full hidden states, a second output (the checkpoint's own std)
            si, sh = int(net["shared_inter"]), int(net["shared_hidden"])
            g = torch.Generator(device="cuda").manual_seed(seed + 77)
            r1 = torch.randn((2 * si, sh), device="cuda", generator=g) * 0.024
            r2 = torch.randn((sh, si), device="cuda", generator=g) * 0.024
            r1, r2 = r1.bfloat16(), r2.bfloat16()
            self.shared = dict(d1=r1, d2=r2, inter=si, fmt="bf16")
            self.two = SecondOutput()
            self.packed_shared = self.packed._replace(shared=_PSW(r1, None, r2, None))
        elif net.get("shared_inter"):
            # one shared expert (same on every rank), MXFP8 E4M3 weights with E8M0 1x32 scales (the checkpoint's)
            si = int(net["shared_inter"])
            g = torch.Generator(device="cuda").manual_seed(seed + 77)
            ws1 = torch.randn((2 * si, H), device="cuda", generator=g) * H**-0.25
            ws2 = torch.randn((H, si), device="cuda", generator=g) * si**-0.25
            a1, b1, c1 = mx_fp8_w(ws1)
            a2, b2, c2 = mx_fp8_w(ws2)
            self.shared = dict(
                ws1=a1, ws1_scale=b1, ws2=a2, ws2_scale=b2, d1=c1, d2=c2, inter=si
            )
            if _PSW is not None:
                self.packed_shared = preshuffle_weights(
                    torch.stack(q1),
                    torch.cat(s1),
                    torch.stack(q2),
                    torch.cat(s2),
                    shared=_PSW(a1, b1, a2, b2),
                )
        torch.cuda.synchronize()

    def shared_ref(self, x):
        """The dense shared expert as the framework runs it (ATOM MiniMaxM3MLP): MXFP8 1x32 input, GEMM1 ->
        bf16, swigluoai in fp32 of the bf16 gate / up -> bf16 -> MXFP8 1x32, GEMM2 -> bf16 (fp32 here).
        """
        sh = self.shared
        si = sh["inter"]
        if sh.get("fmt") == "bf16":
            # KimiMLP: no quantisation; 512 rows at a time
            out = []
            for part in x.split(512):
                h = (part.float() @ sh["d1"].float().T).bfloat16().float()
                a = act_ref(
                    h[:, :si], h[:, si:], "situv2", None, 0.0, self.net["situ_betas"]
                )
                out.append(
                    (a.bfloat16().float() @ sh["d2"].float().T).bfloat16().float()
                )
            return torch.cat(out) if out else torch.zeros_like(x).float()
        if sh.get("fmt") == "mxfp4":
            # MXFP4 weights: AITER's per_1x32 FP4 quant of x and the activation
            h = (mx_fp4_act(x) @ sh["d1"].T).bfloat16().float()
            a = (
                act_ref(h[:, :si], h[:, si:], "swigluoai", 7.0, 1.702)
                .bfloat16()
                .float()
            )
            return (mx_fp4_act(a) @ sh["d2"].T).bfloat16().float()
        if sh.get("fmt", "1x32") != "1x32":
            # DeepSeek V4: x / act quant at the format's group, clamped SiLU-mul (limit 10)
            g, lim = sh["group"], self.net["swiglu_limit"]
            h = (mx_fp8(x.float(), g) @ sh["d1"].T).bfloat16().float()
            a = act_ref(h[:, :si], h[:, si:], "silu", lim, 0.0).bfloat16().float()
            return (mx_fp8(a, g) @ sh["d2"].T).bfloat16().float()
        xq = mx_fp8(x.float())
        h = (xq @ sh["d1"].T).bfloat16().float()
        a = act_ref(h[:, :si], h[:, si:], "swigluoai", 7.0, 1.702).bfloat16().float()
        return (mx_fp8(a) @ sh["d2"].T).bfloat16().float()

    def dense_shared(self, x, layer=0, pre=False):
        """DeepSeek V4: the shared expert as ATOM's Expert runs it (aiter_arm SharedIn with silu_and_mul_mxfp8 /
        ProShared), bf16 ``[T, hidden]``; ``pre``: x's pair from the untimed ``prep`` (Flash).
        """
        obj = self.sh_obj
        obj.select_layer(layer)
        if self.shared["fmt"] == "pro":
            return obj(x)
        return obj(x, pre=pre, act="fused").dense()

    def reference(self, x, ids, wts, act, limit, alpha, fp8_from=None, most=0):
        """This rank's output for its own (x, ids, wts) (fp32): {"fp8y": the big path's three MX fp8 rounding
        points (input, activation, each weighted expert row), "y32": the same without the expert-row
        rounding (a combine that carries bf16 / fp32 rows, e.g. aiter's), "bf16y": the expert rows
        rounded to bf16 (aiter's and the small path's BF16 rows)}; with ``fp8_from`` ({sender rank: its
        bf16_head_tokens}) also "mixy": a small-path call's own mix, the rows those ranks' experts send to
        tokens from their head on rounded to MX fp8, every other row to bf16. With ``most`` (the rows a merged fp8 row
        takes at most) also "moves" ``[world, T, hidden]``: what each rank's merges change of fp8y.
        """
        inter = self.net["inter"]
        T = x.shape[0]
        out = torch.zeros((T, self.net["hidden"]), device="cuda")
        out32 = torch.zeros_like(out)
        outb = torch.zeros_like(out)
        outm = torch.zeros_like(out) if fp8_from else None
        refs = dict(fp8y=out, y32=out32, bf16y=outb)
        if outm is not None:
            refs["mixy"] = outm
        if T == 0:
            return refs
        if most:
            alone, above = merge_marks(ids, self.epr, self.rank)
            joins = ~alone & (above <= most)
            total = torch.zeros((self.world, *out.shape), device="cuda")
            each = torch.zeros_like(total)
        xq = mx_fp8(x.float())
        for e in torch.unique(ids[ids >= 0]).tolist():
            t, k = (ids == e).nonzero(as_tuple=True)
            h = xq[t] @ self.w1d[e].float().T
            a = mx_fp8(
                act_ref(
                    h[:, :inter],
                    h[:, inter:],
                    act,
                    limit,
                    alpha,
                    self.net.get("situ_betas"),
                )
            )
            y = (a @ self.w2d[e].float().T) * wts[t, k, None]
            if most:
                j, d = joins[t, k], e // self.epr
                total[d].index_add_(0, t[j], y[j].bfloat16().float())
                each[d].index_add_(0, t[j], mx_fp8(y[j]))
            out.index_add_(0, t, mx_fp8(y))
            out32.index_add_(0, t, y)
            outb.index_add_(0, t, y.bfloat16().float())
            if outm is not None:
                head = fp8_from.get(e // self.epr)
                ym = y.bfloat16().float()
                if head is not None:
                    ym = torch.where((t >= head)[:, None], mx_fp8(y), ym)
                outm.index_add_(0, t, ym)
        if most:
            # a token with one row of a rank has nothing to merge there
            d = torch.arange(self.world, device="cuda")[:, None, None]
            n = (joins & (ids // self.epr == d)).sum(-1, keepdim=True)
            refs["moves"] = torch.where(n > 1, mx_fp8(total) - each, 0.0)
        return refs


def track_corruption(watch, arm, label, T, out, rank):
    """After a checked call: every earlier checked output (a private clone) must be unchanged. A changed row
    is compared with the same row of this call's output and of every other kept output.
    """
    torch.cuda.synchronize()
    for ent in watch:
        a0, l0, t0, o0, snap = ent
        rows = (o0 != snap).any(-1).nonzero().flatten().tolist()
        if not rows:
            continue
        for r in rows[:4]:
            m = []
            if r < out.shape[0] and torch.equal(o0[r], out[r]):
                m.append("THIS_CALL_ROW")
            for a1, l1, t1, o1, s1 in watch:
                if (
                    r < s1.shape[0]
                    and (a1, l1, t1) != (a0, l0, t0)
                    and torch.equal(o0[r], s1[r])
                ):
                    m.append(f"{a1}/{l1}/{t1}")
            ncol = int((o0[r] != snap[r]).sum())
            print(
                f"CORRUPT r{rank} kept {a0}/{l0}/{t0} row {r} ({ncol} cols) changed during {arm}/{label}/{T};"
                f" rows changed {len(rows)}; equals: {m or 'none'}; out ptr {o0.data_ptr():#x}+{r * o0.stride(0) * 2:#x}",
                flush=True,
            )
        ent[4] = o0.clone()


def run_diag(diag, model, net, rank, world, act, lim, alpha):
    """Rows where arms disagree: per-arm row error vs fp8y, and the diff fitted to each expert's row."""
    inter, epr = net["inter"], net["experts"] // world
    for (label, T), recs in sorted(diag.items()):
        outs = torch.stack([r[1].float() for r in recs])
        _, x, w, ids, ref = recs[0][1:]
        bad = (outs != outs[0:1]).any(-1).any(0).nonzero().flatten().tolist()
        print(
            f"DIAG r{rank} {label} T={T}: {len(bad)} disagreeing rows of {T}",
            flush=True,
        )
        for t in bad[:4]:
            rows = outs[:, t]
            maj = rows.median(0).values
            errs = [
                round(float((rows[i] - ref[t]).norm() / ref[t].norm()), 4)
                for i in range(len(recs))
            ]
            odd = [i for i in range(len(recs)) if not torch.equal(rows[i], maj)]
            xq = mx_fp8(x[t : t + 1].float())
            cs = []
            for k, e in enumerate(ids[t].tolist()):
                h = xq @ model.w1d[e].float().T
                a = mx_fp8(
                    act_ref(
                        h[:, :inter],
                        h[:, inter:],
                        act,
                        lim,
                        alpha,
                        net.get("situ_betas"),
                    )
                )
                cs.append(mx_fp8((a @ model.w2d[e].float().T) * w[t, k])[0])
            for i in odd:
                d = rows[i] - maj
                fit = []
                for k, c in enumerate(cs):
                    r = float(d @ c / (c @ c).clamp_min(1e-12))
                    res = float((d - r * c).norm() / d.norm().clamp_min(1e-12))
                    fit.append(
                        f"k{k}:e{int(ids[t, k])}/r{int(ids[t, k]) // epr} w={float(w[t, k]):.3f} a={r:+.2f} res={res:.2f}"
                    )
                print(
                    f"DIAG r{rank} {label} T={T} row {t} arm {recs[i][0]} errs {dict(zip([r[0] for r in recs], errs))}"
                    f" |d|/|row|={float(d.norm() / maj.norm()):.3f} " + " ".join(fit),
                    flush=True,
                )


def make_inputs(net, T, routing, rank, salt, n=1):
    """``n`` input sets (x bf16, topk_weights fp32, topk_ids int32) of ``T`` tokens for this rank.
    uniform: topk distinct experts uniformly per token. zipf: zipf(1.0) over experts, the hot
    order a permutation shared by all ranks and different per set; topk distinct per token.
    """
    H, E, K = net["hidden"], net["experts"], net["topk"]
    sets = []
    for i in range(n):
        g = torch.Generator(device="cuda").manual_seed(7919 * (salt + i) + rank)
        x = torch.randn((T, H), device="cuda", generator=g)
        if net.get("x_exp"):
            # a power of two per 1x32 group in 2^lo .. 2^hi (f32 sums whose K order rounds differently)
            e = torch.randint(
                net["x_exp"][0],
                net["x_exp"][1] + 1,
                (T, H // 32),
                device="cuda",
                generator=g,
            )
            x = x * torch.exp2(e.float()).repeat_interleave(32, 1)
        x = x.to(torch.bfloat16)
        if routing == "hot":
            # every route on rank 0's experts (rank 0 receives every row: its receive capacity's worst case)
            ids = torch.rand(
                (T, E // dist.get_world_size()), device="cuda", generator=g
            ).argsort(dim=-1, descending=True, stable=True)[:, :K]
        elif routing == "uniform":
            # stable sort: torch.topk's order (and pick at the K-th place) is not deterministic on ties (E=384)
            ids = torch.rand((T, E), device="cuda", generator=g).argsort(
                dim=-1, descending=True, stable=True
            )[:, :K]
        elif routing == "zipf":
            gs = torch.Generator(device="cpu").manual_seed(104729 * (salt + i) + 17)
            perm = torch.randperm(E, generator=gs).cuda()
            p = 1.0 / torch.arange(1, E + 1, device="cuda", dtype=torch.float32)
            probs = torch.empty(E, device="cuda").scatter_(0, perm, p)
            ids = (
                torch.multinomial(probs.expand(T, E), K, replacement=False, generator=g)
                if T
                else torch.zeros((0, K), dtype=torch.long, device="cuda")
            )
        else:
            raise ValueError(routing)
        scores = torch.randn((T, K), device="cuda", generator=g)
        sets.append(
            (
                x.contiguous(),
                scores.softmax(-1).contiguous(),
                ids.to(torch.int32).contiguous(),
            )
        )
    return sets


def check(out, ref, tol=ROW_TOL, base=None):
    """(ok, rows over their tolerance, worst row rel err, relL2, worst row err / its tolerance) -- the op
    worker's check, with relL2 <= ``L2_TOL``. ``base`` (collective): ``ref`` is mixy and ``base`` bf16y; row ``i``
    may be off by ``tol + 2 * q_i``, ``q_i = |ref_i - base_i| / |ref_i|`` (its own FP8 rounding), and the call's
    output (every rank) must be no farther from ``ref`` than from ``base``: a margin of about ``(2 * phi - 1) *
    |ref - base|^2``, ``phi`` the share of 1x32 groups rounded as ``ref`` does (the worker's ``check`` says what
    each part catches)."""
    closer = True
    if base is not None:
        d = torch.zeros(2, dtype=torch.float64)
        if out.shape == ref.shape:
            for j, r in enumerate((ref, base)):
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
    if base is not None:
        lim = tol + 2 * (ref - base.float()).norm(dim=1) / den
    bad = int((err > lim).sum())
    rel = float((out - ref).norm() / ref.norm().clamp_min(1e-6))
    frac = round(float((err / lim).max()), 3)
    ok = bad == 0 and rel <= L2_TOL and closer
    return ok, bad, round(float(err.max()), 4), round(rel, 5), frac


def check_two(arm, model) -> dict:
    """K3's shared rows of the last call against ``shared_ref`` (collective). The op's: relL2 1e-3 and 4e-3 a row (one BF16
    rounding of a saturated activation value the other way moves a row by 5e-4), relL2 3e-3 up to 15 rows. aiter's dense
    chain: 1e-2 and 2e-2 (it is off by up to 6e-3, most where a tuned GEMM splits K).
    """
    two = arm.two
    own = getattr(arm.op, "shared_hidden", 0)
    ok, bad, row, rel, _ = check(
        two.y, model.shared_ref(two.x), tol=4e-3 if own else 2e-2
    )
    lim = (1e-3 if two.x.shape[0] >= 16 else 3e-3) if own else 1e-2
    ok = ok and rel <= lim
    gat = [None] * dist.get_world_size()
    dist.all_gather_object(gat, (ok, bad, row, rel))
    return dict(
        ok=all(v[0] for v in gat),
        bad_rows=sum(max(v[1], 0) for v in gat),
        max_row_err=max(v[2] for v in gat),
        relL2=max(v[3] for v in gat),
    )


def same_two(arm, ref) -> bool:
    """Whether K3's shared rows repeat those of an earlier call: bit for bit from the op; aiter's GEMMs that split K add
    their bf16 partial sums in any order, so its chain only to within ``check_two``'s limit.
    """
    if getattr(arm.op, "shared_hidden", 0) or not ref.numel():
        return torch.equal(arm.two.y, ref)
    y, ref = arm.two.y.float(), ref.float()
    return bool((y - ref).norm() <= 1e-2 * ref.norm())


def small_cap(op) -> int:
    """``MegaMoeOp._small_cap`` (0: off, or an op without the small path)."""
    return int(getattr(op, "_small_cap", 0) or 0)


def is_small(op, max_tokens=None) -> bool:
    """The op's selection rule: small iff (the hint, else m_max) <= the largest one its small path serves (0: off)."""
    top = int(getattr(op, "_small_top", small_cap(op)) or 0)
    return top > 0 and (op.m_max if max_tokens is None else max_tokens) <= top


def small_buckets(arm, mt, ts):
    """``(knobs, kernel module)`` of an arm's call if it takes a small path, else None: ``knobs[r]`` holds
    tok_done / bf16_rows_always / bf16_head_tokens of rank ``r``'s bucket (``ts``: every rank's tokens). mori: the
    op's small path at hint ``mt``; aiter: the small-input runtime ``MegaMoEV2`` routes the call to (its own
    buckets, the same rule), at the row bound the layer passes."""
    if arm.kind == "mega":
        if not arm.small(mt):
            return None
        sp = arm.op._small
        kern = getattr(sp, "kmod", None)
        if kern is None or not hasattr(kern, "_HOT_EXPERT_MIN_ROWS"):
            from mori.ops.mega_moe._vendor.small import kernel as kern
        return [sp.kwargs(sp.bucket(t)) for t in ts], kern
    layer = getattr(arm, "layer", None)
    moe = getattr(layer, "moe", None)
    if not getattr(moe, "_small_m_runtimes", None):
        return None
    plan = moe._bundle_plan
    route, cap = plan.route_for(max(ts) if layer._sync_max else layer.m_max)
    if route != "small_m":
        return None
    rt = moe._small_m_runtimes[plan.small_m_mtprs.index(cap)]
    if not hasattr(rt, "launch_config"):
        return None  # an aiter without it: fp8y / y32 as its other routes
    k1s = [rt.launch_config(t).gemm1_knobs for t in ts]
    knobs = [
        dict(tok_done=k.tok_done, bf16_rows_always=k.bf16_rows_always, bf16_head_tokens=k.bf16_head_tokens)
        for k in k1s
    ]  # fmt: skip
    return knobs, sys.modules[type(rt).__module__]


def small_fp8_ranks(arm, mt, ids, tokens):
    """{rank: its bf16_head_tokens} of the ranks whose GEMM2 sends FP8 rows in this call, None if it takes no small
    path (``small_buckets``), by the kernel's plan rule (``_plan_flag``): a bucket (by the rank's own tokens)
    without tok_done / bf16_rows_always, and >= 512 * (topk + 1) routed rows or an expert of >= 256 rows on the
    rank; rows to tokens below the head stay BF16. Collective. With ``split`` (calls on row slices) every rank that
    may.
    """
    if arm.kind == "mega" and not arm.small(mt):
        return None
    if arm.kind != "mega" and not getattr(getattr(arm, "layer", None), "moe", None):
        return None
    world = dist.get_world_size()
    ts = [None] * world
    dist.all_gather_object(ts, int(tokens))
    sb = small_buckets(arm, mt, ts)
    if sb is None:
        return None
    knobs, kern = sb
    m = arm.op if arm.kind == "mega" else arm.layer.moe
    experts, topk = m.experts, m.topk
    epr = experts // world
    cnt = torch.bincount(ids[ids >= 0].long().flatten(), minlength=experts).cpu()
    dist.all_reduce(cnt)
    out = {}
    for r in range(world):
        kw = knobs[r]
        if kw.get("tok_done") or kw.get("bf16_rows_always"):
            continue
        c = cnt[r * epr : (r + 1) * epr]
        hot = int(c.max()) >= kern._HOT_EXPERT_MIN_ROWS
        if arm.split > 1 or hot or int(c.sum()) >= kern._fp8_rows_min_rows(topk):
            out[r] = int(kw.get("bf16_head_tokens", 0))
    return out


def check_refs(arm, fp8_ranks=None) -> dict:
    """{reference: per-row tolerance} of an arm's call; the closest reference it passes decides (see best_ref).
    ``fp8_ranks`` None: no small path (mori's big path: fp8y, bf16y with BF16 rows; aiter's other routes: fp8y /
    y32). A small path
    (mori's, or aiter's small-input route): bf16y, and in a call where a rank sends FP8 rows (``fp8_ranks``) also
    mixy, both at 2 % (mixy plus each row's own FP8 rounding: check_all); calls on row slices (``split``) decide FP8
    rows per slice, so they take fp8y / y32 at aiter's tolerance instead.
    """
    if fp8_ranks is None:
        if arm.kind != "mega":
            return {"fp8y": ROW_TOL, "y32": ROW_TOL}
        if getattr(arm.op, "comb_rows", "fp8") == "bf16":
            return {"bf16y": SMALL_ROW_TOL}
        return {"fp8y": ROW_TOL}
    if fp8_ranks and arm.split > 1:
        return {"bf16y": SMALL_ROW_TOL, "fp8y": ROW_TOL, "y32": ROW_TOL}
    return {"bf16y": SMALL_ROW_TOL, **({"mixy": SMALL_ROW_TOL} if fp8_ranks else {})}


def fp8_merges(arm) -> int:
    """The rows a merged fp8 row of the arm's big path takes at most; 0: it merges none."""
    mg = getattr(arm.op, "_mg", None) if arm.kind == "mega" else None
    return mg[0] if mg and arm.op.comb_rows == "fp8" else 0


def add_shared(refs, sr) -> dict:
    """``refs`` plus the shared expert's bf16 rows ``sr``: bf16(f32(bf16(routed)) + f32(shared)), the framework's add."""
    return {
        k: v if k == "moves" else (v.bfloat16().float() + sr).bfloat16().float()
        for k, v in refs.items()
    }


def check_all(out, refs, tols) -> dict:
    """{reference: check()} for each reference of ``tols``; mixy is checked with bf16y as its base (collective), fp8y
    with the merged rows ``out`` has (``moves``)."""
    refs = dict(refs)
    if "fp8y" in tols and "moves" in refs:
        refs["fp8y"] = with_merges(out, refs["fp8y"], refs["moves"])
    return {
        n: check(out, refs[n], t, refs["bf16y"] if n == "mixy" else None)
        for n, t in tols.items()
    }


def best_ref(names, gat):
    """The closest reference (max relL2 over ranks) among those every rank passes, else among all."""
    ok = [n for n in names if all(v[1][n][0] for v in gat)]
    return min(ok or names, key=lambda n: max(v[1][n][3] for v in gat))


# --- arms -----------------------------------------------------------------------------------


@contextlib.contextmanager
def env_set(env):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def small_knobs(spec):
    """``small_set=key=v+bucket.key=v+...`` (``a/b/c``: a tuple): the small kernel's compile kwargs for every bucket
    (or ``bucket``'s) of the ops built inside."""
    knobs: dict = {}
    for tok in (t.strip() for t in str(spec or "").split("+")):
        if tok:
            bk, _, v = tok.partition("=")
            b, _, k = bk.rpartition(".")
            val = tuple(int(x) for x in v.split("/")) if "/" in v else int(v)
            knobs.setdefault(int(b) if b else 0, {})[k] = val
    if not knobs:
        yield
        return
    import mori.ops.mega_moe.op as mop

    orig = mop.SmallPath
    mop.SmallPath = lambda *a, **k: orig(*a, **{**k, "knobs": knobs})
    try:
        yield
    finally:
        mop.SmallPath = orig


def parse_arms(spec):
    arms = []
    for part in [p for p in spec.split(";") if p.strip()]:
        name, _, rest = part.partition(":")
        env, kw = {}, {}
        for item in [i for i in rest.split(",") if i.strip()]:
            k, _, v = item.strip().partition("=")
            if k.isupper():
                env[k] = v
            else:
                try:
                    kw[k] = ast.literal_eval(v)
                except (ValueError, SyntaxError):
                    kw[k] = v
        arms.append(dict(name=name.strip(), env=env, kw=kw))
    return arms


class Arm:
    """``fn(x, w, ids, mt, layer)``: one layer call; ``mt`` = the ``max_tokens`` hint (None: none; aiter arms ignore
    it); ``layer``: the chain position (``--chain``), which picks the layer's weight copy.
    """

    def __init__(self, name, env, fn, op=None, m_max=0, kind="mega", shared=False):
        self.name, self.env, self.fn, self.op, self.m_max, self.kind = (
            name,
            env,
            fn,
            op,
            m_max,
            kind,
        )
        self.shared = shared
        # Kimi K3's shared expert: a second output, not a term of the first (``SecondOutput``)
        self.two = None
        self.prep = (
            None  # untimed per-replay input prep (an aiter shared arm's seam pair)
        )
        self.warm = set()
        self.t_max = m_max  # the largest T this arm runs (a fused shared arm: its small cap, no big path)
        self.split = (
            1  # split=: calls on row slices, each with the hint ceil(mt / split)
        )

    def small(self, mt):
        """Whether this arm's op calls take the small path at EP-wide hint ``mt`` (per slice with ``split``)."""
        if self.kind != "mega":
            return False
        return is_small(self.op, -(-mt // self.split) if mt and self.split > 1 else mt)

    def call(self, x, w, ids, mt=None, layer=0):
        if (x.shape[0], mt, layer) not in self.warm:
            with env_set(self.env):
                y = self.fn(x, w, ids, mt, layer)
            self.warm.add((x.shape[0], mt, layer))
            return y
        return self.fn(x, w, ids, mt, layer)


def op_fn(op, hint, wsets=None, split=1, shared_dense=None, two=None):
    """An op arm's call; ``max_tokens=`` only with ``--hint`` (and an op that takes it). ``wsets``: the chain's
    per-layer expert weights (layer l takes ``wsets[l % len]``, passed as ``expert_weights=``). ``split`` > 1:
    ``split`` calls on consecutive row slices (EP-wide hint ceil(mt / split)) into one output, as a caller without
    the capacity would do. ``shared_dense(x, layer)``: passed as the op's ``shared_dense``. ``two`` (``SecondOutput``):
    the op's second output, from ``two.x`` into ``two.y``.
    """

    def f(x, w, i, mt=None, layer=0):
        kw = {} if mt is None or not hint else dict(max_tokens=mt)
        if wsets:
            kw["expert_weights"] = wsets[layer % len(wsets)]
        if shared_dense is not None:
            kw["shared_dense"] = lambda xx: shared_dense(xx, layer)
        if two is not None:
            y, two.y = op(x, w, i, shared_x=two.x, **kw)
            return y
        if split <= 1:
            return op(x, w, i, **kw)
        T = x.shape[0]
        out = torch.empty_like(x)
        h = -(-(op.m_max if mt is None else mt) // split)
        if "max_tokens" in kw:
            kw["max_tokens"] = h
        for j in range(split):
            a, b = min(T, j * h), min(T, (j + 1) * h)
            op(x[a:b], w[a:b], i[a:b], out=out[a:b], **kw)
        return out

    return f


def clone_weights(w):
    """A device copy of a weights NamedTuple (nested tuples and non-tensors kept as they are)."""
    return type(w)(
        *(
            (
                clone_weights(t)
                if isinstance(t, tuple)
                else t.clone() if torch.is_tensor(t) else t
            )
            for t in w
        )
    )


def aiter_fn(layer_fn, copies=None):
    """An aiter arm's call; ``copies``: the chain's per-layer weights (MegaMoEV2.bind_weights before the layer's call,
    as ATOM binds per layer; every copy's W2 table is built by the eager warm calls before a graph capture).
    """

    def f(x, w, i, mt=None, layer=0):
        if copies:
            layer_fn.moe.bind_weights(*copies[layer % len(copies)])
        if hasattr(layer_fn, "select_layer"):
            layer_fn.select_layer(
                layer
            )  # the shared expert's weight copy of this layer
        return layer_fn(x, w, i)

    return f


def dense_shared_fn(model, inner, mode=1, copies=1):
    """``inner`` (a routed-only op call) + the standalone shared expert with aiter's dense kernels, as the
    framework runs it: dynamic_mxfp8_quant -> MXFP8 GEMM (bf16) -> act + quant -> MXFP8 GEMM (bf16) -> bf16 add
    (one rounding of f32(routed) + f32(shared)). ``mode`` 2: ATOM's path, x quant = ATOM's quantize_fp8 (aiter's
    dynamic_mxfp8_quant takes the next scale when a group's amax / 448 is a power of 2) and act + quant =
    ATOM's one Triton kernel (``atom_swiglu_oai.swiglu_oai_split_mxfp8``, MiniMaxM3MLP's path); 1: aiter
    swiglu_and_mul (swigluoai 1.702 / 7) then dynamic_mxfp8_quant. ``copies`` > 1 (``--chain``): layer l runs
    shared-expert weight copy l % copies.
    """
    z = m3_dense(model, mode, copies)

    def fn(x, w, i, mt=None, layer=0):
        y = inner(x, w, i, mt, layer)
        if x.shape[0] == 0:
            return y
        return torch.add(y, z(x, layer))

    return fn


def m3_dense(model, mode=1, copies=1):
    """:func:`dense_shared_fn`'s shared expert alone: ``z(x, layer)``, bf16 ``[T, hidden]``."""
    from aiter.ops.activation import swiglu_and_mul
    from atom_swiglu_oai import swiglu_oai_split_mxfp8
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle
    from aiter.ops.shuffle import shuffle_weight
    from aiter.ops.triton.quant import dynamic_mxfp8_quant
    from mm_atom_ref import quantize_fp8

    sh = model.shared
    if sh.get("fmt") == "mxfp4":
        # ATOM's MXFP4 path (mm_atom_ref.shared_expert_fp4), whatever ``mode``
        from mm_atom_ref import atom_fp4_weights, shared_expert_fp4

        w4 = atom_fp4_weights(sh["ws1"], sh["ws1_scale"], sh["ws2"], sh["ws2_scale"])
        sets4 = [w4] + [tuple(t.clone() for t in w4) for _ in range(copies - 1)]
        return lambda x, layer=0: shared_expert_fp4(x, *sets4[layer % len(sets4)])
    e8 = getattr(torch, "float8_e8m0fnu", torch.uint8)
    w1 = shuffle_weight(sh["ws1"], layout=(16, 16))
    w2 = shuffle_weight(sh["ws2"], layout=(16, 16))
    s1, s2 = sh["ws1_scale"].view(e8), sh["ws2_scale"].view(e8)
    si = sh["inter"]
    sets = [(w1, w2, s1, s2)] + [
        tuple(t.clone() for t in (w1, w2, s1, s2)) for _ in range(copies - 1)
    ]

    def z(x, layer=0):
        w1, w2, s1, s2 = sets[layer % len(sets)]
        xq, xs = quantize_fp8(x) if mode == 2 else dynamic_mxfp8_quant(x)
        h = gemm_a8w8_blockscale_bpreshuffle(xq, w1, xs.view(e8), s1)
        if mode == 2:
            aq, as_ = swiglu_oai_split_mxfp8(h, 1.702, 1.0, 7.0)
        else:
            a = torch.empty((x.shape[0], si), dtype=torch.bfloat16, device=x.device)
            swiglu_and_mul(a, h)
            aq, as_ = dynamic_mxfp8_quant(a)
        return gemm_a8w8_blockscale_bpreshuffle(aq, w2, as_.view(e8), s2)

    return z


def k3_dense_fn(model, inner, wsets):
    """Kimi K3: ``inner`` (a routed-only call), then the shared expert as ATOM's KimiMLP runs it (``mm_atom_ref``), on
    one stream, with the op arms' weights (``wsets``: the chain's per-layer copies). No add: a second output.
    """
    from mm_atom_ref import shared_expert_bf16

    b, lb = model.net["situ_betas"]

    def fn(x, w, i, mt=None, layer=0):
        y = inner(x, w, i, mt, layer)
        sw = wsets[layer % len(wsets)].shared
        model.two.y = model.two.x
        if x.shape[0]:
            model.two.y = shared_expert_bf16(
                model.two.x, sw.w1, sw.w2, beta=b, linear_beta=lb
            )
        return y

    return fn


def dsv4_dense_fn(model, inner, pre=False):
    """DeepSeek V4: ``inner`` (a routed-only op call) with ATOM's dense shared expert (``Model.dense_shared``): the
    shared expert first, then routed, then ``routed + shared`` on one stream. ``pre``: x's pair from the arm's
    untimed ``prep`` (V4.1 Flash, the seam pair)."""

    def fn(x, w, i, mt=None, layer=0):
        z = model.dense_shared(x, layer, pre) if x.shape[0] else None
        y = inner(x, w, i, mt, layer)
        return y if z is None else y + z

    return fn


# --- main -----------------------------------------------------------------------------------


def _wkey():
    """The constructor's weights keyword: ``expert_weights``, else ``weights``."""
    return (
        "expert_weights"
        if "expert_weights" in inspect.signature(MegaMoeOp.__init__).parameters
        else "weights"
    )


def main():
    global _WKEY
    _WKEY = _wkey()
    p = argparse.ArgumentParser()
    p.add_argument("--net", choices=sorted(NETS), default="m3")
    p.add_argument(
        "--experts",
        type=int,
        default=0,
        help="override the net's expert count (e.g. 448 = flash with 64 redundant experts)",
    )
    p.add_argument(
        "--m-max",
        default="256",
        help="one or more, comma separated (an instance per arm and m_max)",
    )
    p.add_argument("--tokens", default="1,2,4,8,16,32,64,128,256")
    p.add_argument("--routing", choices=("uniform", "zipf", "hot"), default="uniform")
    p.add_argument("--arms", default="mori:")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--replays", type=int, default=30)
    p.add_argument(
        "--b2b",
        type=int,
        default=0,
        help="dev: each sample = mean of this many calls back to back",
    )
    p.add_argument(
        "--chain",
        type=int,
        default=0,
        help="chain mode: the timing graph holds N back-to-back layer calls, layer l on its own weight copy "
        "(expert weights, aiter's bound weights, the dense shared expert's); per-call time = graph "
        "time / N, so the ranks' launch skew lands on the first call only. 0: one call a graph",
    )
    p.add_argument(
        "--aiter-first",
        action="store_true",
        help="with --aiter: aiter's arms built and timed before the op arms (the reverse build order)",
    )
    p.add_argument(
        "--pad-gb",
        type=float,
        default=0.0,
        help="allocate (and keep) this many GiB after the model, before the first arm's weights",
    )
    p.add_argument(
        "--same-weights",
        default="",
        help="with --aiter: comma list of aiter instances (one per route and m_max, in build order, 0-based; "
        "its +sh / shin arms share it) or 'all', that bind the op arms' weight copies (the same bytes; raises if "
        "they differ) instead of their own",
    )
    p.add_argument(
        "--alt-order",
        action="store_true",
        help="time the arms in list order on even rounds and in reverse on odd ones",
    )
    p.add_argument(
        "--empty-cache",
        action="store_true",
        help="release the torch allocator's cached blocks after the model and after every arm build, so no arm's "
        "weights reuse an earlier build's freed blocks",
    )
    p.add_argument(
        "--chain-copies",
        type=int,
        default=0,
        help="with --chain: distinct weight copies (layer l takes copy l %% K); 0: one a layer",
    )
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--check", action="store_true")
    p.add_argument("--aiter", action="store_true")
    p.add_argument(
        "--aiter-dense",
        type=int,
        default=0,
        help="with --aiter and --shared: every aiter arm also as '<arm>+sh', + the dense shared expert "
        "(the mode of the op arms' dense=: 2 ATOM act + quant, 1 aiter act then quant); 0: off",
    )
    p.add_argument(
        "--aiter-routes",
        default="",
        help="with --aiter: comma list of routes (env AITER_ARM_ROUTE per arm, name aiter:<route>); "
        "'route@M': that route built once at m_max M (name aiter:<route>@M), whatever --m-max",
    )
    p.add_argument(
        "--reverse-arms",
        action="store_true",
        help="reverse the built arm list (the other arm order in one process)",
    )
    p.add_argument(
        "--aiter-shin",
        default="",
        help="with --aiter, comma list of aiter_arm.SHARED_MODES (fused, fusedP, dense, denseA, pro, proalt): "
        "every aiter arm also with that shared expert (V4.1-Flash-shaped FP8 SharedIn, or V4 Pro's ProShared); no "
        "reference check (the fused arms check themselves vs routed + dense)",
    )
    p.add_argument(
        "--uneven-time",
        default="",
        help="';'-separated per-rank T patterns (comma lists, one value a rank) timed after --tokens",
    )
    p.add_argument(
        "--act",
        choices=("auto", "silu", "swigluoai"),
        default="auto",
        help="override the net's activation (auto: the net's; silu if the op lacks act=)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--flush-mb",
        type=int,
        default=0,
        help="write a buffer of this many MiB before every timed replay (L2 + MALL cold weights, as in a "
        "model where the other layers run in between); 0: off",
    )
    p.add_argument(
        "--diag",
        action="store_true",
        help="with --check: decompose rows where arms disagree",
    )
    p.add_argument(
        "--dump",
        default="",
        help="with --check: save every checked output to DIR/<arm>_<check>_<T>_r<rank>.pt "
        "(uneven / skew with --hint: <arm>_<check>_<T>_mt<max_tokens>_r<rank>.pt)",
    )
    p.add_argument(
        "--uneven",
        default="",
        help="with --check: the uneven check's T per rank (comma list)",
    )
    p.add_argument(
        "--skew",
        type=int,
        default=0,
        help="with --check: this many back-to-back calls (no host sync) of the uneven pattern rotated per "
        "call, rank (call %% world) late by ~20 ms, each checked",
    )
    p.add_argument(
        "--shared",
        type=int,
        default=0,
        help="the net's shared expert intermediate size (3072 for M3, 6144 for K3); builds its weights and "
        "checks every arm with dense=, sd=1 or shared_inter= against routed + shared (K3: against each)",
    )
    p.add_argument(
        "--shared-fmt",
        choices=("1x32", "mxfp4", "v41", "pro"),
        default="1x32",
        help="with --shared: the shared expert's format (mxfp4: MiniMax M3's MXFP4 checkpoint, ATOM's dense FP4 chain); "
        "v41 / pro: DeepSeek V4.1 Flash (32x32) / V4 Pro (128x128) "
        "block-scaled weights from aiter_arm (aiter's shared arms use the same), op arms dense=3 / dense=4 add ATOM's "
        "dense chain; an op arm with sd=1 passes it (1x32: dense=2's) as the op's shared_dense (checked as "
        "routed + shared)",
    )
    p.add_argument(
        "--tpat",
        "--time-frac",
        dest="tpat",
        default="",
        help="timing with uneven T: per-rank fractions of T (comma list, world entries); rank r runs "
        "round(T * f[r]) tokens, the hint is the max over ranks; '' = uniform T",
    )
    p.add_argument(
        "--hint",
        action="store_true",
        help="pass max_tokens = the max T over ranks to every MegaMoeOp arm (ignored by an op without it)",
    )
    args = p.parse_args()

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if not dist.is_initialized():
        dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    uid = UniqueId.from_bytes(payload[0])

    net = dict(NETS[args.net])
    if args.experts:
        net["experts"] = args.experts
    if args.shared:
        net["shared_inter"] = args.shared
        net["shared_fmt"] = args.shared_fmt
        if net.get("shared_hidden"):
            net["shared_fmt"] = "bf16"
    op_has_act = "act" in inspect.signature(MegaMoeOp.__init__).parameters
    act = net["act"] if args.act == "auto" else args.act
    if act != "silu" and not op_has_act and parse_arms(args.arms):
        log(
            rank,
            f"NOTE: this MegaMoeOp has no act= keyword: {act} -> silu (limit {net['swiglu_limit']}) "
            "in the op AND the reference",
        )
        act = "silu"
    net["act"] = act
    hint = (
        args.hint and "max_tokens" in inspect.signature(MegaMoeOp.__call__).parameters
    )
    if args.hint and not hint:
        log(rank, "NOTE: --hint ignored: this MegaMoeOp has no max_tokens= keyword")
    m_maxes = [int(v) for v in args.m_max.split(",")]
    tokens = [int(v) for v in args.tokens.split(",")]
    arms_spec = parse_arms(args.arms)
    multi_m = len(m_maxes) > 1
    log(
        rank,
        f"BENCH net={args.net} {json.dumps(net)} m_max={m_maxes} tokens={tokens} routing={args.routing} "
        f"arms={[a['name'] for a in arms_spec]} aiter={args.aiter} rounds={args.rounds} replays={args.replays} "
        f"check={args.check} op_has_act={op_has_act} hint={hint} flush_mb={args.flush_mb} chain={args.chain} "
        f"chain_copies={args.chain_copies}",
    )

    # windows of every instance + margin (two device communicators per instance)
    wb = 0
    wb_keys = set(inspect.signature(MegaMoeOp.window_bytes_for).parameters) & {
        "send_slack",
        "head_rows",
        "_head_rows",
        "small",
        "shared_inter",
        "comb_rows",
    }
    n_inst = 0
    for mi, mm in enumerate(m_maxes):
        for a in arms_spec:
            if "m_max" in a["kw"] and mi:
                continue  # an arm with its own m_max is built once
            if "mm" in a["kw"] and int(a["kw"]["mm"]) != mm:
                continue  # an arm keyword mm=N builds the arm only for --m-max N
            n_inst += 1
            with env_set(a["env"]):
                kw = {k: v for k, v in a["kw"].items() if k in wb_keys}
                wb += MegaMoeOp.window_bytes_for(
                    world,
                    experts=net["experts"],
                    topk=net["topk"],
                    hidden=net["hidden"],
                    m_max=int(a["kw"].get("m_max", mm)) // int(a["kw"].get("split", 1)),
                    **kw,
                )
    vmm = wb + (256 << 20) * n_inst + (512 << 20)
    t0 = time.time()
    model = Model(net, rank, world, seed=args.seed, keep_ref=args.check)
    log(rank, f"model built in {time.time() - t0:.1f}s; per_rank_vmm={vmm >> 20} MiB")
    if args.empty_cache:
        torch.cuda.empty_cache()
    pad = (  # noqa: F841  (kept to the end of main)
        torch.empty(int(args.pad_gb * (1 << 30)), dtype=torch.uint8, device="cuda")
        if args.pad_gb > 0
        else None
    )

    op_kw = dict(
        experts=net["experts"],
        topk=net["topk"],
        hidden=net["hidden"],
        inter=net["inter"],
        **{_WKEY: model.packed},
        swiglu_limit=net["swiglu_limit"],
    )
    if op_has_act:
        op_kw.update(act=act, swiglu_alpha=net["swiglu_alpha"])
    if act == "situv2":
        op_kw.update(zip(("situ_beta", "situ_linear_beta"), net["situ_betas"]))
    results, checks = [], []
    n_copies = (args.chain_copies or args.chain) if args.chain > 1 else 1
    if model.sh_obj is not None:
        base = model.sh_obj.sets[0]
        model.sh_obj.sets = [base] + [
            tuple(t.clone() for t in base) for _ in range(n_copies - 1)
        ]
    wcopies = (
        {}
    )  # id(base weights) -> the chain's per-layer copies (copy 0 = the base), shared by the arms

    def layer_weights(base):
        if n_copies <= 1:
            return None
        if id(base) not in wcopies:
            wcopies[id(base)] = [base] + [
                clone_weights(base) for _ in range(n_copies - 1)
            ]
        return wcopies[id(base)]

    def uniq(name):
        n, k = name, 2
        while any(a.name == n for a in arms):
            n, k = f"{name}#{k}", k + 1
        return n

    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        arms = []

        def build_mori():
            for mi, mm in enumerate(m_maxes):
                for a in arms_spec:
                    own_mm = "m_max" in a["kw"]
                    if own_mm and mi:
                        continue  # built once, at its own m_max
                    akw = dict(a["kw"])
                    only = akw.pop("mm", None)
                    if only is not None and int(only) != mm:
                        continue
                    dense = int(akw.pop("dense", 0))
                    split = int(akw.pop("split", 1))
                    sd = int(akw.pop("sd", 0))
                    # an arm keyword m_max= overrides --m-max
                    mm_a = int(akw.pop("m_max", mm))
                    fused_sh = bool(akw.get("shared_inter"))
                    if fused_sh:
                        # hook for the fused shared mode (shared_inter=3072): the op's weights carry the expert
                        akw[_WKEY] = model.packed_shared
                    sset = akw.pop("small_set", "")
                    with env_set(a["env"]), small_knobs(sset):
                        op = MegaMoeOp(comm, m_max=mm_a // split, **{**op_kw, **akw})
                    name = uniq(
                        f"{a['name']}@{mm}" if multi_m and not own_mm else a["name"]
                    )
                    pre = bool(model.shared) and model.shared.get("fmt") == "v41"
                    sd_fn = None
                    if model.two is not None:
                        pass  # K3: k3_dense_fn, below
                    elif sd and (model.shared or {}).get("fmt", "1x32") in (
                        "1x32",
                        "mxfp4",
                    ):
                        # M3: ATOM's dense shared expert (dense=2's)
                        sd_fn = m3_dense(model, 2, n_copies)
                    elif sd:

                        def sd_fn(xx, layer):
                            return model.dense_shared(xx, layer, pre)

                    two = model.two if dense or sd or fused_sh else None
                    if two is not None:
                        sd_fn = None
                    fn = op_fn(
                        op,
                        hint,
                        layer_weights(akw[_WKEY] if fused_sh else model.packed),
                        split,
                        sd_fn,
                        two if fused_sh else None,
                    )
                    if two is not None:
                        if not fused_sh:
                            sws = layer_weights(model.packed_shared)
                            fn = k3_dense_fn(model, fn, sws or [model.packed_shared])
                    elif dense in (3, 4):
                        fn = dsv4_dense_fn(model, fn, pre=dense == 3)
                    elif dense:
                        fn = dense_shared_fn(model, fn, dense, n_copies)
                    arms.append(
                        Arm(
                            name,
                            a["env"],
                            fn,
                            op,
                            mm_a,
                            shared=(bool(dense or sd) or fused_sh) and two is None,
                        )
                    )
                    arms[-1].two = two
                    if dense == 3 or (sd and pre):
                        arms[-1].prep = model.sh_obj.prep
                    arms[-1].split = split
                    if (
                        fused_sh
                        and two is None
                        and small_cap(op)
                        and not getattr(op, "_sh_big", False)
                    ):
                        arms[-1].t_max = min(mm_a, small_cap(op))
                    if small_cap(op):
                        log(rank, f"NOTE: {name}: small path cap {small_cap(op)}")
                    if args.empty_cache:
                        torch.cuda.empty_cache()

        def build_aiter():
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import aiter_arm  # noqa: E402

            # --aiter-routes (or env AITER_ARM_ROUTES) "auto~bf16@1024,...": one aiter arm per route and m_max;
            # "route:N" skips that route on instances with m_max > N
            spec = args.aiter_routes or os.environ.get("AITER_ARM_ROUTES", "")
            routes = [r for r in spec.split(",") if r] or [None]
            # "route@M": one instance at m_max M; the others once per --m-max. "route~W": combine_wire W (bf16 / fp8 /
            # auto; the arm's name carries it), else AITER_ARM_WIRE
            todo = [
                (rt, mm, multi_m)
                for mm in m_maxes
                for rt in routes
                if not rt or "@" not in rt
            ]
            todo += [
                (rt.split("@")[0], int(rt.split("@")[1]), True)
                for rt in routes
                if rt and "@" in rt
            ]
            same = {v.strip() for v in args.same_weights.split(",") if v.strip()}
            inst = -1
            for rt, mm, tag_mm in todo:
                wire = None
                if rt and "~" in rt:
                    rt, wire = rt.split("~")
                if rt and ":" in rt:
                    rt, lim_mm = rt.split(":")
                    if mm > int(lim_mm):
                        continue
                inst += 1
                t0 = time.time()
                f = aiter_arm.make_aiter_layer(
                    rank=rank,
                    world=world,
                    net=dict(net),
                    m_max=mm,
                    w1=model.raw["w1"],
                    w1_scale=model.raw["w1_scale"],
                    w2=model.raw["w2"],
                    w2_scale=model.raw["w2_scale"],
                    device=torch.device("cuda", torch.cuda.current_device()),
                    **({} if rt is None else dict(route=rt)),
                    **({} if wire is None else dict(combine_wire=wire)),
                )
                an = "aiter:" + str(
                    getattr(f, "name", rt or getattr(aiter_arm, "NAME", "default"))
                )
                if wire:
                    an += f"~{wire}"
                cw = None
                base = tuple(f.moe._construction_weights)
                if "all" in same or str(inst) in same:
                    # the op arms' weight sets (the same bytes), viewed as aiter's construction tensors
                    ws = layer_weights(model.packed) or [model.packed]
                    cw = [
                        tuple(
                            t.view(torch.uint8).view(b.shape)
                            for t, b in zip((w.w1, w.w1_scale, w.w2, w.w2_scale), base)
                        )
                        for w in ws
                    ]
                    if not all(
                        torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                        for a, b in zip(cw[0], base)
                    ):
                        raise RuntimeError(
                            "--same-weights: aiter's weights differ from the op's"
                        )
                elif n_copies > 1:
                    cw = [base] + [
                        tuple(t.clone() for t in base) for _ in range(n_copies - 1)
                    ]
                fa = aiter_fn(f, cw)
                arms.append(
                    Arm(
                        uniq(f"{an}@{mm}" if tag_mm else an),
                        {},
                        fa,
                        None,
                        mm,
                        kind="aiter",
                    )
                )
                # small_buckets reads its small-input route's FP8-row rule
                arms[-1].layer = f
                if args.aiter_dense:
                    # the same aiter instance + the dense shared expert (an arm of its own; DeepSeek V4: ATOM's
                    # Expert, as the op arms' sd=1)
                    v4 = (model.shared or {}).get("fmt", "1x32") in ("v41", "pro")
                    pre_a = v4 and model.shared["fmt"] == "v41"
                    if model.two is not None:
                        sws = layer_weights(model.packed_shared)
                        fd = k3_dense_fn(model, fa, sws or [model.packed_shared])
                    elif v4:
                        fd = dsv4_dense_fn(model, fa, pre=pre_a)
                    else:
                        fd = dense_shared_fn(model, fa, args.aiter_dense, n_copies)
                    arms.append(
                        Arm(
                            uniq(f"{an}+sh@{mm}" if tag_mm else f"{an}+sh"),
                            {},
                            fd,
                            None,
                            mm,
                            kind="aiter",
                            shared=model.two is None,
                        )
                    )
                    arms[-1].two = model.two
                    arms[-1].layer = f
                    if pre_a:
                        arms[-1].prep = model.sh_obj.prep
                for mode in [m for m in args.aiter_shin.split(",") if m]:
                    # the same aiter instance called with shared_in= (an arm of its own)
                    fs = aiter_arm.shared_layer(
                        f, rank, mode, copies=n_copies, shared=model.sh_obj
                    )
                    arms.append(
                        Arm(
                            uniq(
                                f"aiter:{fs.name}@{mm}"
                                if tag_mm
                                else f"aiter:{fs.name}"
                            ),
                            {},
                            aiter_fn(fs, cw),
                            None,
                            mm,
                            kind="aiter",
                        )
                    )
                    arms[-1].nocheck = True
                    arms[-1].prep = getattr(fs, "prep", None)
                log(rank, f"NOTE: built {an}@{mm} in {time.time() - t0:.1f}s")
                if args.empty_cache:
                    torch.cuda.empty_cache()

        # build order: --aiter-first builds (and times) aiter's arms before the op arms
        for build in (
            (build_aiter, build_mori) if args.aiter_first else (build_mori, build_aiter)
        ):
            if build is build_mori or args.aiter:
                build()
        if args.reverse_arms:
            arms.reverse()  # the other arm order (timing interleaves arms in list order)
        log(rank, f"ARMS {[a.name for a in arms]}")
        torch.cuda.synchronize()
        dist.barrier()

        # --- correctness ------------------------------------------------------------------
        if args.check:
            lim, alpha = net["swiglu_limit"], net["swiglu_alpha"]

            def run_check(arm, label, T, salt, graph=False, mt=None):
                ((x, w, ids),) = make_inputs(net, T, args.routing, rank, salt)
                mt = mt if hint else None
                if arm.two:
                    (arm.two.x,) = arm.two.inputs(net, T, rank, salt)
                if graph and T > 0:
                    sx, sw, sids = x.clone(), w.clone(), ids.clone()
                    arm.call(sx, sw, sids, mt)
                    torch.cuda.synchronize()
                    dist.barrier()
                    g = torch.cuda.CUDAGraph()
                    with env_set(arm.env), torch.cuda.graph(g):
                        y = arm.fn(sx, sw, sids, mt)
                    ((nx, nw, nids),) = make_inputs(
                        net, T, args.routing, rank, salt + 1
                    )
                    sx.copy_(nx), sw.copy_(nw), sids.copy_(nids)
                    if arm.two:
                        arm.two.x.copy_(arm.two.inputs(net, T, rank, salt + 1)[0])
                        arm.two.y.fill_(float("nan"))
                    if arm.prep is not None:
                        arm.prep(sx)
                    y.fill_(float("nan"))
                    torch.cuda.synchronize()
                    dist.barrier()
                    g.replay()
                    torch.cuda.synchronize()
                    out = y.clone()
                    x, w, ids = nx, nw, nids
                    del g
                else:
                    out = arm.call(x, w, ids, mt).clone()
                    torch.cuda.synchronize()
                if args.dump:
                    os.makedirs(args.dump, exist_ok=True)
                    torch.save(
                        out.cpu(),
                        # an uneven dump carries the call's hint: arms capped at another t_max make other calls
                        os.path.join(
                            args.dump,
                            f"{arm.name}_{label}_{T}"
                            f"{f'_mt{mt}' if label == 'uneven' and mt else ''}_r{rank}.pt",
                        ),
                    )
                fp8r = small_fp8_ranks(arm, mt, ids, T)
                small = fp8r is not None
                most = 0 if small else fp8_merges(arm)
                refs = model.reference(x, ids, w, act, lim, alpha, fp8r, most)
                if arm.shared and T > 0:
                    refs = add_shared(refs, model.shared_ref(x))
                if args.diag and T > 0:
                    ((px, pw, pids),) = make_inputs(
                        net, T, args.routing, rank, salt + (1 if graph else 0)
                    )
                    for nm, a_, b_ in (
                        ("x", x, px),
                        ("topk_weights", w, pw),
                        ("topk_ids", ids, pids),
                    ):
                        ch = (
                            (a_ != b_)
                            .reshape(a_.shape[0], -1)
                            .any(1)
                            .nonzero()
                            .flatten()
                            .tolist()
                        )
                        if ch:
                            t0 = ch[0]
                            print(
                                f"INPUT r{rank} {arm.name}/{label}/{T}: {nm} changed in {len(ch)} rows, e.g. row {t0}:"
                                f" {b_[t0].tolist() if nm != 'x' else '...'} -> {a_[t0].tolist() if nm != 'x' else '...'}",
                                flush=True,
                            )
                    if not (
                        torch.equal(x, px)
                        and torch.equal(w, pw)
                        and torch.equal(ids, pids)
                    ):
                        r0 = model.reference(px, pids, pw, act, lim, alpha)["fp8y"]
                        print(
                            f"INPUT r{rank} {arm.name}/{label}/{T}: vs the pristine inputs {check(out, r0, ROW_TOL)}",
                            flush=True,
                        )
                    track_corruption(watch, arm.name, label, T, out, rank)
                    watch.append([arm.name, label, T, out, out.clone()])
                    diag.setdefault((label, T), []).append(
                        (arm.name, out, x, w, ids, refs["fp8y"])
                    )
                # check_refs: big path fp8y; small paths bf16y (+ mixy with FP8 rows); aiter's others fp8y / y32
                tols = check_refs(arm, fp8r)
                names = list(tols)
                rs = check_all(out, refs, tols)
                gat = [None] * world
                # the relL2 against the f32 reference without row rounding (y32), for every arm
                dist.all_gather_object(
                    gat, [T, rs, check(out, refs["y32"], ROW_TOL)[3]]
                )
                best = best_ref(names, gat)
                ok = all(v[1][best][0] for v in gat)
                rec = dict(
                    arm=arm.name,
                    check=label,
                    T=[v[0] for v in gat] if label == "uneven" else T,
                    ok=ok,
                    ref=best,
                    bad_rows=sum(max(v[1][best][1], 0) for v in gat),
                    max_row_err=max(v[1][best][2] for v in gat),
                    relL2=max(v[1][best][3] for v in gat),
                    relL2_y32=max(v[2] for v in gat),
                    row_vs_tol=max(v[1][best][4] for v in gat),
                )
                if len(names) > 1:
                    rec["relL2_by_ref"] = {
                        n: max(v[1][n][3] for v in gat) for n in names
                    }
                if arm.kind == "mega":
                    rec.update(path="small" if small else "big", hint=mt)
                elif small:
                    rec["path"] = "small"
                if fp8r:
                    rec["fp8_ranks"] = sorted(fp8r)
                if arm.two:
                    r2 = check_two(arm, model)
                    rec.update(ok=ok and r2["ok"], shared=r2)
                    ok = rec["ok"]
                checks.append(rec)
                log(rank, "CHECK " + json.dumps(rec))
                log(
                    rank,
                    f"  {arm.name:>16} {label:>7} T={rec['T']}: maxrow={rec['max_row_err']} "
                    f"relL2={rec['relL2']} (ref {best}) {'PASS' if ok else 'FAIL'}",
                )

            def run_skew(arm, uts, calls):
                """``calls`` back-to-back calls, no host sync: T per rank = ``uts`` rotated by the call, rank (call
                % world) late by ~20 ms; every output checked at the end."""
                tss = [
                    [uts[(r + j) % world] for r in range(world)] for j in range(calls)
                ]
                ins = [
                    make_inputs(net, ts[rank], args.routing, rank, 9100 + j)[0]
                    for j, ts in enumerate(tss)
                ]
                torch.cuda.synchronize()
                dist.barrier()
                outs, twos = [], []
                for j, ((x, w, ids), ts) in enumerate(zip(ins, tss)):
                    if j % world == rank:
                        torch.cuda._sleep(40_000_000)
                    if arm.two:
                        (arm.two.x,) = arm.two.inputs(net, ts[rank], rank, 9100 + j)
                    outs.append(arm.call(x, w, ids, max(ts) if hint else None).clone())
                    if arm.two:
                        twos.append((arm.two.x, arm.two.y.clone()))
                torch.cuda.synchronize()
                if args.dump:
                    # the call's hint in the name: arms capped at another t_max make other calls
                    for j, (ts, out) in enumerate(zip(tss, outs)):
                        mtn = f"_mt{max(ts)}" if hint else ""
                        torch.save(
                            out.cpu(),
                            os.path.join(
                                args.dump,
                                f"{arm.name}_skew{j}_{ts[rank]}{mtn}_r{rank}.pt",
                            ),
                        )
                for j, ((x, w, ids), ts, out) in enumerate(zip(ins, tss, outs)):
                    mt = max(ts) if hint else None
                    fp8r = small_fp8_ranks(arm, mt, ids, ts[rank])
                    tols = check_refs(arm, fp8r)
                    names = list(tols)
                    most = 0 if fp8r is not None else fp8_merges(arm)
                    refs = model.reference(x, ids, w, act, lim, alpha, fp8r, most)
                    if arm.shared and x.shape[0] > 0:
                        refs = add_shared(refs, model.shared_ref(x))
                    rs = check_all(out, refs, tols)
                    gat = [None] * world
                    dist.all_gather_object(
                        gat, [ts[rank], rs, check(out, refs["y32"], ROW_TOL)[3]]
                    )
                    best = best_ref(names, gat)
                    ok = all(v[1][best][0] for v in gat)
                    rec = dict(
                        arm=arm.name,
                        check=f"skew{j}",
                        T=[v[0] for v in gat],
                        ok=ok,
                        ref=best,
                        bad_rows=sum(max(v[1][best][1], 0) for v in gat),
                        max_row_err=max(v[1][best][2] for v in gat),
                        relL2=max(v[1][best][3] for v in gat),
                        relL2_y32=max(v[2] for v in gat),
                        row_vs_tol=max(v[1][best][4] for v in gat),
                    )
                    if fp8r:
                        rec["fp8_ranks"] = sorted(fp8r)
                    if arm.two:
                        arm.two.x, arm.two.y = twos[j]
                        r2 = check_two(arm, model)
                        rec.update(ok=ok and r2["ok"], shared=r2)
                        ok = rec["ok"]
                    checks.append(rec)
                    log(rank, "CHECK " + json.dumps(rec))
                    log(
                        rank,
                        f"  {arm.name:>16} skew{j} T={rec['T']}: maxrow={rec['max_row_err']} "
                        f"relL2={rec['relL2']} (ref {best}) {'PASS' if ok else 'FAIL'}",
                    )

            diag, watch = {}, []
            for ai, arm in enumerate(arms):
                if getattr(arm, "nocheck", False):
                    continue
                for ti, T in enumerate(tokens):
                    if T > arm.t_max:
                        continue
                    run_check(arm, "eager", T, salt=1000 + 10 * ti, mt=T)
                    run_check(arm, "graph", T, salt=5000 + 10 * ti, graph=True, mt=T)
                pat = [1, 3, 17, 64, 255, 777, 4096]
                uts = [
                    0 if r == world - 1 else min(arm.t_max, pat[r % len(pat)])
                    for r in range(world)
                ]
                if args.uneven:
                    uts = [min(arm.t_max, int(v)) for v in args.uneven.split(",")][
                        :world
                    ]
                run_check(arm, "uneven", uts[rank], salt=9000, mt=max(uts))
                if args.skew:
                    run_skew(arm, uts, args.skew)
            torch.cuda.synchronize()
            dist.barrier()
            if args.diag:
                run_diag(diag, model, net, rank, world, act, lim, alpha)
            dist.barrier()

        # --- timing -------------------------------------------------------------------------
        if args.rounds > 0:
            tpat = [float(v) for v in args.tpat.split(",")] if args.tpat else None
            cases = []
            for T in tokens:
                # --tpat: this rank's T and the EP-wide max (the hint)
                t_of = [
                    T if tpat is None else int(round(T * tpat[r % len(tpat)]))
                    for r in range(world)
                ]
                cases.append((T, t_of[rank], max(t_of), t_of))
            for pat in [v for v in args.uneven_time.split(";") if v.strip()]:
                tr = [int(v) for v in pat.split(",")]
                assert len(tr) == world, f"--uneven-time {pat}: one T a rank"
                cases.append(("u" + "/".join(map(str, tr)), tr[rank], max(tr), tr))
            for ti, (T, t_rank, t_top, t_of) in enumerate(cases):
                live = [a for a in arms if t_top <= a.t_max]
                if not live:
                    continue
                sets = make_inputs(
                    net, t_rank, args.routing, rank, salt=20000 + 100 * ti, n=N_SETS
                )
                sx, sw, sids = (t.clone() for t in sets[0])
                sets2 = None
                if model.two is not None:
                    sets2 = model.two.inputs(
                        net, t_rank, rank, 20000 + 100 * ti, N_SETS
                    )
                    model.two.x = sets2[0].clone()
                graphs = {}
                mt = t_top if hint else None
                n_chain = max(1, args.chain)
                for arm in live:
                    if arm.prep is not None:
                        arm.prep(sx)
                    # every layer once eagerly (compiles, per-weights tables) before the capture; the last layer's
                    # eager output is the chain check's reference
                    for layer in range(min(n_chain, n_copies)):
                        y_ref = arm.call(sx, sw, sids, mt, layer)
                    y_ref = (
                        y_ref.clone()
                        if n_chain > 1 and (n_chain - 1) % n_copies == layer
                        else None
                    )
                    z_ref = arm.two.y.clone() if arm.two else None
                    torch.cuda.synchronize()
                    dist.barrier()
                    g = torch.cuda.CUDAGraph()
                    try:
                        with env_set(arm.env), torch.cuda.graph(g):
                            for layer in range(n_chain):
                                y = arm.fn(sx, sw, sids, mt, layer)
                        graphs[arm.name] = g
                        if y_ref is not None:
                            # chain check: one replay, the last layer's output bit-exact vs its eager call
                            torch.cuda.synchronize()
                            dist.barrier()
                            g.replay()
                            torch.cuda.synchronize()
                            same = bool(torch.equal(y, y_ref))
                            if arm.two:
                                same &= same_two(arm, z_ref)
                            dmax = (
                                float((y.float() - y_ref.float()).abs().max())
                                if y.numel()
                                else 0.0
                            )
                            gat = [None] * world
                            dist.all_gather_object(gat, (same, dmax))
                            rec = dict(
                                arm=arm.name,
                                check=f"chain{n_chain}",
                                T=T,
                                ok=all(v[0] for v in gat),
                                bad_ranks=[r for r, v in enumerate(gat) if not v[0]],
                                max_abs_diff=max(v[1] for v in gat),
                            )
                            checks.append(rec)
                            log(rank, "CHECK " + json.dumps(rec))
                    except Exception as e:  # noqa: BLE001
                        log(
                            rank,
                            f"NOTE: {arm.name} T={T}: graph capture failed ({type(e).__name__}: {e}); eager",
                        )
                        graphs[arm.name] = None
                    torch.cuda.synchronize()
                    dist.barrier()
                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                flush_buf = (
                    torch.empty(args.flush_mb << 20, dtype=torch.uint8, device="cuda")
                    if args.flush_mb > 0
                    else None
                )

                def replay(arm, n):
                    # every arm sees the same input sets (their routings differ with zipf)
                    ts = []
                    g = graphs[arm.name]
                    for k in range(n):
                        s = sets[k % N_SETS]
                        sx.copy_(s[0]), sw.copy_(s[1]), sids.copy_(s[2])
                        if sets2 is not None:
                            model.two.x.copy_(sets2[k % N_SETS])
                        if arm.prep is not None:
                            arm.prep(sx)
                        if flush_buf is not None:
                            flush_buf.fill_(k & 255)
                        torch.cuda.synchronize()
                        dist.barrier()
                        ev0.record()
                        for _ in range(max(1, args.b2b)):
                            if g is not None:
                                g.replay()
                            else:
                                for layer in range(n_chain):
                                    arm.fn(sx, sw, sids, mt, layer)
                        ev1.record()
                        torch.cuda.synchronize()
                        ts.append(
                            ev0.elapsed_time(ev1) * 1000.0 / max(1, args.b2b) / n_chain
                        )
                    return ts

                for arm in live:
                    replay(arm, args.warmup)
                per_round = {a.name: [] for a in live}
                for ri in range(args.rounds):
                    meds = {}
                    for arm in live[::-1] if args.alt_order and ri % 2 else live:
                        ts = sorted(replay(arm, args.replays))
                        meds[arm.name] = ts[len(ts) // 2]
                    gat = [None] * world
                    dist.all_gather_object(gat, meds)
                    for a in live:
                        per_round[a.name].append(max(m[a.name] for m in gat))
                for a in live:
                    rs = sorted(per_round[a.name])
                    rec = dict(
                        what=a.name,
                        net=args.net,
                        T=T,
                        m_max=a.m_max,
                        routing=args.routing,
                        act=act,
                        path=(
                            ("small" if a.small(mt) else "big")
                            if a.kind == "mega"
                            else a.kind
                        ),
                        med_us=round(rs[len(rs) // 2], 1),
                        min_us=round(rs[0], 1),
                        max_us=round(rs[-1], 1),
                        rounds=[round(v, 1) for v in per_round[a.name]],
                        replays=args.replays,
                        **({"t_ranks": t_of} if tpat or isinstance(T, str) else {}),
                        chain=n_chain,
                        copies=min(n_chain, n_copies),
                        flush_mb=args.flush_mb,
                    )
                    results.append(rec)
                    log(rank, "RESULT " + json.dumps(rec))
                del graphs
                torch.cuda.synchronize()
                dist.barrier()

        torch.cuda.synchronize()
        dist.barrier()
        for arm in arms:
            if arm.op is not None and getattr(arm.op, "_builds", None):
                # every big-path build this arm ran (rank 0): GEMM1 tile rows, single-workgroup layout, the
                # g1small choices (w1_cm, w2_cm, tile_n, short_rows), the GEMM2 item, early GEMM2 workgroups
                g2s = sorted(
                    {
                        (k[0], k[6], k[8], k[9], k[10])
                        for k in arm.op._builds
                        if len(k) > 10 and isinstance(k[9], tuple)
                    }
                )
                log(rank, f"BUILDS {arm.name}: (sbm, lay1, small, g2, early) {g2s}")
        for arm in arms:
            if arm.op is not None:
                arm.op.close()
        torch.cuda.synchronize()
        comm.barrier()

    if rank == 0:
        if results:
            names = list(dict.fromkeys(r["what"] for r in results))
            per = (
                f"per call of a {args.chain}-call chain"
                if args.chain > 1
                else "one call a graph"
            )
            print(
                f"\nTABLE net={args.net} routing={args.routing} act={act} world={world} flush_mb={args.flush_mb} "
                + (f"tpat={args.tpat} (T = the max over ranks) " if args.tpat else "")
                + f"(us, {per}: median of rounds [min-max]; ratio vs {names[0]})"
            )
            print(f"{'T':>6} " + " ".join(f"{n:>26}" for n in names))
            for T in tokens:
                row = {r["what"]: r for r in results if r["T"] == T}
                if not row:
                    continue
                base = row.get(names[0])
                cells = []
                for n in names:
                    r = row.get(n)
                    if r is None:
                        cells.append(f"{'-':>26}")
                        continue
                    ratio = (
                        f" x{r['med_us'] / base['med_us']:.2f}"
                        if base and n != names[0]
                        else ""
                    )
                    cells.append(
                        f"{r['med_us']:>8.1f} [{r['min_us']:.0f}-{r['max_us']:.0f}]{ratio}".rjust(
                            26
                        )
                    )
                print(f"{T:>6} " + " ".join(cells))
        if checks:
            nf = sum(not c["ok"] for c in checks)
            print(
                f"\nCHECKS: {len(checks)} run, {nf} FAIL"
                + ("" if nf == 0 else " <-- FAIL")
            )
    dist.barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
