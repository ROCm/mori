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
"""MegaMoE bench (round 10, shared): A/B arms of ``MegaMoeOp`` (and optionally aiter) on one node.

Run with torchrun, one node, world 4 or 8 (any world dividing the experts). Every arm is its own ``MegaMoeOp`` instance; an arm's env vars are set
while it is constructed and during its warm call + graph capture per token count, then restored.
Chain mode (``--chain N``): the graph holds N back-to-back calls, layer l on its own copy of the weights (the
op's ``expert_weights=``, aiter's ``bind_weights``, the dense shared expert's), and the reported time is the
graph's / N: the launch skew between ranks lands on the first call only, as in a model's layer stack.
Timing: one CUDA graph per (arm, T) holding one layer call (N with ``--chain N``); per replay: copy the next pre-generated
input set into the graph's static buffers, synchronize, barrier, event, replay, event; per round
every rank's median over the replays, the slowest rank's median is the round's value; the reported
number is the median over rounds (+ min/max). Arms are interleaved per round (A B A B ...).

Prints one ``RESULT {json}`` per (arm, T) (rank 0), ``CHECK {json}`` per correctness check, and a
final table. ``--check`` checks every arm against the torch reference (the PR worker's
``Model.reference``: MX fp8 at the input, the activation output and each weighted expert row) at
every T (eager + a graph replay with fresh inputs), plus one uneven call (one rank at 0 tokens).
A ``MegaMoeOp`` call on the small path is checked against ``bf16y`` (BF16 expert rows, per-row 2 %),
a big-path call against ``fp8y``. ``--rounds 0`` skips timing.

Arm spec: ``--arms "a:MM_X=1,MM_Y=2;b:"``; an UPPERCASE key is an env var, a lowercase key is a
``MegaMoeOp`` constructor keyword (value parsed as a python literal, e.g. ``head_rows=128``).
Small path: ``--arms "final:MM_SMALL=0;small:;coh2:MM_SMALL_COH=2"`` (auto up to m_max 512), ``small=512``
as a keyword; ``--hint`` passes ``max_tokens`` = the max T over ranks to every op arm (with m_max > cap,
the hint is what selects the small path).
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

from mori.cco import Communicator, UniqueId
from mori.ops.mega_moe import MegaMoeOp, preshuffle_weights

try:  # r17: the shared expert's weights (absent before the shared mode)
    from mori.ops.mega_moe import preshuffle_shared_weights as _PSW
except ImportError:
    _PSW = None

NETS = {
    # MiniMax M3 / M3.1 Flash: 128 experts top-4, swigluoai (alpha 1.702, limit 7)
    "m3": dict(
        experts=128,
        topk=4,
        hidden=6144,
        inter=3072,
        act="swigluoai",
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    ),
    # r17b2: M3 + the shared expert as a 17th routed expert of each rank (own tokens, weight 1.0; experts = 17 x world)
    "m3x": dict(
        experts=136,
        topk=5,
        hidden=6144,
        inter=3072,
        act="swigluoai",
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
        x17=True,
    ),
    # DeepSeek V4 Flash / Pro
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
ROW_TOL = 0.08  # the PR worker's per-row tolerance
SMALL_ROW_TOL = (
    0.02  # the worker's per-row tolerance of a small-path call against bf16y
)
L2_TOL = 0.02  # relL2 gate (the PR kernel: ~0.0035)
N_SETS = 8  # pre-generated input sets rotated per replay
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def log(rank, *a):
    if rank == 0:
        print(*a, flush=True)


# --- MX formats (the PR worker's) -----------------------------------------------------------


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


def mx_fp8(x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    g = x.reshape(-1, shape[-1] // 32, 32)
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


def act_ref(gate, up, act, limit, alpha):
    """fp32 activation of the reference (before the MX fp8 rounding of its output)."""
    if act == "silu":
        if limit > 0:
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        return F.silu(gate) * up
    if act == "swigluoai":
        # aiter MegaMoEV2 act="swigluoai": gate = min(gate, limit), up = clamp(up, -limit, limit),
        # out = gate * sigmoid(alpha * gate) * (up + 1)
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        return gate * torch.sigmoid(alpha * gate) * (up + 1.0)
    raise ValueError(act)


# --- model ----------------------------------------------------------------------------------


class Model:
    """Random experts (the worker's recipe: seed + 1000 + rank per rank's generator). Every rank
    regenerates every rank's experts when the reference is needed, so the reference is local.
    """

    def __init__(
        self, net, rank, world, seed=0, keep_ref=False, w1f8=False, sh17=False
    ):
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
                a1, b1, c1 = mx_fp8_w(w1) if w1f8 else mx_fp4(w1)
                if sh17 and le == self.epr - 1:
                    # r17b2 proxy (--sh17): the 17th expert's w1 also in MXFP8 (its GEMM1 reads it with sh17=1 arms;
                    # the reference takes it for every arm)
                    f1, fs1, c1 = mx_fp8_w(w1)
                    if src == rank:
                        self.sh17_raw = (f1, fs1)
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
        if w1f8:
            # r17b2 (MM_W1F8): every expert's w1 in MXFP8 (the 17th expert's tile, measured on the routed experts)
            from mori.ops.mega_moe.tile_f8 import shuffle_weight_f8
            from mori.ops.mega_moe.weights import MegaMoeWeights, _shuffle_scale

            z1 = torch.zeros(
                (self.epr, 2 * inter, H // 2), dtype=torch.uint8, device="cuda"
            )
            p4 = preshuffle_weights(
                z1, torch.cat(s1), torch.stack(q2), torch.cat(s2)
            )  # w2 only
            self.packed = MegaMoeWeights(
                shuffle_weight_f8(torch.stack(q1), gate_up=True),
                _shuffle_scale(torch.cat(s1), self.epr, gate_up=True),
                p4.w2,
                p4.w2_scale,
            )
        else:
            self.packed = preshuffle_weights(
                torch.stack(q1), torch.cat(s1), torch.stack(q2), torch.cat(s2)
            )
        if sh17:
            from mori.ops.mega_moe.tile_f8 import shuffle_weight_f8
            from mori.ops.mega_moe.weights import _shuffle_scale

            f1, fs1 = self.sh17_raw
            self.sh17 = (
                shuffle_weight_f8(f1[None], gate_up=True).contiguous(),
                _shuffle_scale(fs1, 1, gate_up=True).contiguous(),
            )
        self.shared = None
        if net.get("shared_inter"):
            # r17: one shared expert (same on every rank), MXFP8 E4M3 weights with E8M0 1x32 scales (the checkpoint's)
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
        """r17: the dense shared expert as the framework runs it (ATOM MiniMaxM3MLP): MXFP8 1x32 input, GEMM1 ->
        bf16, swigluoai in fp32 of the bf16 gate / up -> bf16 -> MXFP8 1x32, GEMM2 -> bf16 (fp32 here).
        """
        sh = self.shared
        si = sh["inter"]
        xq = mx_fp8(x.float())
        h = (xq @ sh["d1"].T).bfloat16().float()
        a = act_ref(h[:, :si], h[:, si:], "swigluoai", 7.0, 1.702).bfloat16().float()
        return (mx_fp8(a) @ sh["d2"].T).bfloat16().float()

    def reference(self, x, ids, wts, act, limit, alpha):
        """This rank's output for its own (x, ids, wts) (fp32): {"fp8y": the PR's three MX fp8 rounding
        points (input, activation, each weighted expert row), "y32": the same without the expert-row
        rounding (a combine that carries bf16 / fp32 rows, e.g. aiter's), "bf16y": the expert rows
        rounded to bf16 (aiter's and the small path's BF16 rows)}."""
        inter = self.net["inter"]
        T = x.shape[0]
        out = torch.zeros((T, self.net["hidden"]), device="cuda")
        out32 = torch.zeros_like(out)
        outb = torch.zeros_like(out)
        if T == 0:
            return dict(fp8y=out, y32=out32, bf16y=outb)
        xq = mx_fp8(x.float())
        for e in torch.unique(ids[ids >= 0]).tolist():
            t, k = (ids == e).nonzero(as_tuple=True)
            h = xq[t] @ self.w1d[e].float().T
            a = mx_fp8(act_ref(h[:, :inter], h[:, inter:], act, limit, alpha))
            y = (a @ self.w2d[e].float().T) * wts[t, k, None]
            out.index_add_(0, t, mx_fp8(y))
            out32.index_add_(0, t, y)
            outb.index_add_(0, t, y.bfloat16().float())
        return dict(fp8y=out, y32=out32, bf16y=outb)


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
                a = mx_fp8(act_ref(h[:, :inter], h[:, inter:], act, lim, alpha))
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
        x = torch.randn((T, H), device="cuda", generator=g).to(torch.bfloat16)
        if net.get("x17"):
            # r17b2 (--net m3x): the shared expert as a 17th expert of every rank (local id 16), every own token's
            # 5th route at weight 1.0; the 4 routed picks uniform over the other 16 experts of every rank
            W, e17 = E // 17, 17
            j = torch.rand((T, 16 * W), device="cuda", generator=g).argsort(
                dim=-1, descending=True, stable=True
            )[:, :4]
            ids = torch.cat(
                [
                    (j // 16) * e17 + j % 16,
                    torch.full(
                        (T, 1), rank * e17 + 16, dtype=torch.long, device="cuda"
                    ),
                ],
                1,
            )
            sc = torch.randn((T, 4), device="cuda", generator=g).softmax(-1)
            wts = torch.cat([sc, torch.ones((T, 1), device="cuda")], 1)
            sets.append(
                (x.contiguous(), wts.contiguous(), ids.to(torch.int32).contiguous())
            )
            continue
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


def check(out, ref, tol=ROW_TOL):
    """(ok, rows over ``tol``, worst row rel err, relL2) -- the PR worker's check."""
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
    bad = int((err > tol).sum())
    rel = float((out - ref).norm() / ref.norm().clamp_min(1e-6))
    return bad == 0 and rel <= L2_TOL, bad, round(float(err.max()), 4), round(rel, 5)


def small_cap(op) -> int:
    """``MegaMoeOp._small_cap`` (0: off, or an op without the small path)."""
    return int(getattr(op, "_small_cap", 0) or 0)


def is_small(op, max_tokens=None) -> bool:
    """The op's selection rule: small iff cap > 0 and (the hint, else m_max) <= cap."""
    cap = small_cap(op)
    return cap > 0 and (op.m_max if max_tokens is None else max_tokens) <= cap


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


def parse_arms(spec):
    arms = []
    for part in [p for p in spec.split(";") if p.strip()]:
        name, _, rest = part.partition(":")
        env, kw = {}, {}
        for item in [i for i in rest.split(",") if i.strip()]:
            k, _, v = item.strip().partition("=")
            if k.isupper() or k.startswith("MM_"):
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


def op_fn(op, hint, wsets=None, split=1):
    """An op arm's call; ``max_tokens=`` only with ``--hint`` (and an op that takes it). ``wsets``: the chain's
    per-layer expert weights (layer l takes ``wsets[l % len]``, passed as ``expert_weights=``). ``split`` > 1:
    ``split`` calls on consecutive row slices (EP-wide hint ceil(mt / split)) into one output, as a caller without
    the capacity would do."""

    def f(x, w, i, mt=None, layer=0):
        kw = {} if mt is None or not hint else dict(max_tokens=mt)
        if wsets:
            kw["expert_weights"] = wsets[layer % len(wsets)]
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
        return layer_fn(x, w, i)

    return f


def dense_shared_fn(model, inner, mode=1, copies=1):
    """r17: ``inner`` (a routed-only op call) + the standalone shared expert with aiter's dense kernels, as the
    framework runs it: dynamic_mxfp8_quant -> MXFP8 GEMM (bf16) -> act + quant -> MXFP8 GEMM (bf16) -> bf16 add
    (one rounding of f32(routed) + f32(shared)). ``mode`` 2: ATOM's path, x quant = ATOM's quantize_fp8 (aiter's
    dynamic_mxfp8_quant takes the next scale when a group's amax / 448 is a power of 2) and act + quant =
    ATOM's one Triton kernel (``atom_swiglu_oai.swiglu_oai_split_mxfp8``, MiniMaxM3MLP's path); 1: aiter
    swiglu_and_mul (swigluoai 1.702 / 7) then dynamic_mxfp8_quant. ``copies`` > 1 (``--chain``): layer l runs
    shared-expert weight copy l % copies.
    """
    from aiter.ops.activation import swiglu_and_mul
    from atom_swiglu_oai import swiglu_oai_split_mxfp8
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle
    from aiter.ops.shuffle import shuffle_weight
    from aiter.ops.triton.quant import dynamic_mxfp8_quant
    from mm_atom_ref import quantize_fp8

    sh = model.shared
    e8 = getattr(torch, "float8_e8m0fnu", torch.uint8)
    w1 = shuffle_weight(sh["ws1"], layout=(16, 16))
    w2 = shuffle_weight(sh["ws2"], layout=(16, 16))
    s1, s2 = sh["ws1_scale"].view(e8), sh["ws2_scale"].view(e8)
    si = sh["inter"]
    sets = [(w1, w2, s1, s2)] + [
        tuple(t.clone() for t in (w1, w2, s1, s2)) for _ in range(copies - 1)
    ]

    def fn(x, w, i, mt=None, layer=0):
        y = inner(x, w, i, mt, layer)
        if x.shape[0] == 0:
            return y
        w1, w2, s1, s2 = sets[layer % len(sets)]
        xq, xs = quantize_fp8(x) if mode == 2 else dynamic_mxfp8_quant(x)
        h = gemm_a8w8_blockscale_bpreshuffle(xq, w1, xs.view(e8), s1)
        if mode == 2:
            aq, as_ = swiglu_oai_split_mxfp8(h, 1.702, 1.0, 7.0)
        else:
            a = torch.empty((x.shape[0], si), dtype=torch.bfloat16, device=x.device)
            swiglu_and_mul(a, h)
            aq, as_ = dynamic_mxfp8_quant(a)
        z = gemm_a8w8_blockscale_bpreshuffle(aq, w2, as_.view(e8), s2)
        return torch.add(y, z)

    return fn


# --- main -----------------------------------------------------------------------------------


def _wkey():
    """The constructor's weights keyword (``expert_weights`` from the merged #1214 on)."""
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
        "--m-max",
        default="256",
        help="one or more, comma separated (an instance per arm and m_max)",
    )
    p.add_argument("--tokens", default="1,2,4,8,16,32,64,128,256")
    p.add_argument("--routing", choices=("uniform", "zipf", "hot"), default="uniform")
    p.add_argument("--arms", default="p1214:")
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
        help="with --aiter: comma list of routes (env AITER_ARM_ROUTE per arm, name aiter:<route>)",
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
        "(uneven: <arm>_uneven_<T>_mt<max_tokens>_r<rank>.pt)",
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
        "--sh17",
        action="store_true",
        help="r17b2 proxy (--net m3x): the 17th expert's w1 in MXFP8 too; arms with sh17=1 read it",
    )
    p.add_argument(
        "--w1f8",
        action="store_true",
        help="r17b2: every expert's w1 in MXFP8 and MM_W1F8=1 for every arm (the fp8-weight GEMM1 tile)",
    )
    p.add_argument(
        "--shared",
        type=int,
        default=0,
        help="r17: the net's shared expert intermediate size (3072 for M3); builds its weights and "
        "checks every arm with dense=1 or shared_inter= against routed + shared",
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
    if net.get("x17"):
        net["experts"] = 17 * world
    if args.shared:
        net["shared_inter"] = args.shared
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
    }
    for mm in m_maxes:
        for a in arms_spec:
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
    n_inst = len(m_maxes) * len(arms_spec)
    vmm = wb + (256 << 20) * n_inst + (512 << 20)
    t0 = time.time()
    if args.w1f8:
        os.environ["MM_W1F8"] = "1"  # every arm's op takes the fp8 w1
    model = Model(
        net,
        rank,
        world,
        seed=args.seed,
        keep_ref=args.check,
        w1f8=args.w1f8,
        sh17=args.sh17,
    )
    log(rank, f"model built in {time.time() - t0:.1f}s; per_rank_vmm={vmm >> 20} MiB")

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
    results, checks = [], []
    n_copies = (args.chain_copies or args.chain) if args.chain > 1 else 1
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
            for mm in m_maxes:
                for a in arms_spec:
                    akw = dict(a["kw"])
                    dense = int(akw.pop("dense", 0))
                    sh17 = int(akw.pop("sh17", 0))
                    split = int(akw.pop("split", 1))
                    # an arm keyword m_max= overrides --m-max
                    mm_a = int(akw.pop("m_max", mm))
                    fused_sh = bool(akw.get("shared_inter"))
                    if fused_sh:
                        # hook for the fused shared mode (agent S, shared_inter=3072): the op's weights carry the expert
                        akw[_WKEY] = model.packed_shared
                    with env_set(a["env"]):
                        op = MegaMoeOp(comm, m_max=mm_a // split, **{**op_kw, **akw})
                    if sh17:
                        op._sh17 = model.sh17
                    name = uniq(f"{a['name']}@{mm}" if multi_m else a["name"])
                    fn = op_fn(
                        op,
                        hint,
                        layer_weights(akw[_WKEY] if fused_sh else model.packed),
                        split,
                    )
                    if dense:
                        fn = dense_shared_fn(model, fn, dense, n_copies)
                    arms.append(
                        Arm(
                            name, a["env"], fn, op, mm_a, shared=bool(dense) or fused_sh
                        )
                    )
                    arms[-1].split = split
                    if fused_sh and small_cap(op):
                        arms[-1].t_max = min(mm_a, small_cap(op))
                    if small_cap(op):
                        log(rank, f"NOTE: {name}: small path cap {small_cap(op)}")

        def build_aiter():
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import aiter_arm  # noqa: E402

            # --aiter-routes (or env AITER_ARM_ROUTES) "auto,small,...": one aiter arm per route and m_max;
            # "route:N" skips that route on instances with m_max > N (aiterbase)
            spec = args.aiter_routes or os.environ.get("AITER_ARM_ROUTES", "")
            routes = [r for r in spec.split(",") if r] or [None]
            for mm in m_maxes:
                for rt in routes:
                    if rt and ":" in rt:
                        rt, lim_mm = rt.split(":")
                        if mm > int(lim_mm):
                            continue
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
                    )
                    an = "aiter:" + str(
                        getattr(f, "name", rt or getattr(aiter_arm, "NAME", "default"))
                    )
                    cw = None
                    if n_copies > 1:
                        base = tuple(f.moe._construction_weights)
                        cw = [base] + [
                            tuple(t.clone() for t in base) for _ in range(n_copies - 1)
                        ]
                    fa = aiter_fn(f, cw)
                    arms.append(
                        Arm(
                            uniq(f"{an}@{mm}" if multi_m else an),
                            {},
                            fa,
                            None,
                            mm,
                            kind="aiter",
                        )
                    )
                    if args.aiter_dense:
                        # the same aiter instance + the dense shared expert (an arm of its own)
                        fd = dense_shared_fn(model, fa, args.aiter_dense, n_copies)
                        arms.append(
                            Arm(
                                uniq(f"{an}+sh@{mm}" if multi_m else f"{an}+sh"),
                                {},
                                fd,
                                None,
                                mm,
                                kind="aiter",
                                shared=True,
                            )
                        )
                    log(rank, f"NOTE: built {an}@{mm} in {time.time() - t0:.1f}s")

        # build order: --aiter-first builds (and times) aiter's arms before the op arms
        for build in (
            (build_aiter, build_mori) if args.aiter_first else (build_mori, build_aiter)
        ):
            if build is build_mori or args.aiter:
                build()
        torch.cuda.synchronize()
        dist.barrier()

        # --- correctness ------------------------------------------------------------------
        if args.check:
            lim, alpha = net["swiglu_limit"], net["swiglu_alpha"]

            def run_check(arm, label, T, salt, graph=False, mt=None):
                ((x, w, ids),) = make_inputs(net, T, args.routing, rank, salt)
                mt = mt if hint else None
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
                refs = model.reference(x, ids, w, act, lim, alpha)
                if arm.shared and T > 0:
                    # out = bf16(f32(bf16(routed)) + f32(shared_bf16)), the framework's routed + shared add
                    sr = model.shared_ref(x)
                    refs = {
                        k: (v.bfloat16().float() + sr).bfloat16().float()
                        for k, v in refs.items()
                    }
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
                # MegaMoeOp arms: bf16y on the small path, else the PR's rounding points (fp8y); other arms:
                # the closer of fp8y / y32
                small = arm.small(mt)
                names = (
                    (["bf16y"] if small else ["fp8y"])
                    if arm.kind == "mega"
                    else ["fp8y", "y32"]
                )
                rs = {
                    n: check(out, refs[n], SMALL_ROW_TOL if small else ROW_TOL)
                    for n in names
                }
                gat = [None] * world
                dist.all_gather_object(gat, [T, rs])
                best = min(names, key=lambda n: max(v[1][n][3] for v in gat))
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
                )
                if len(names) > 1:
                    rec["relL2_by_ref"] = {
                        n: max(v[1][n][3] for v in gat) for n in names
                    }
                if arm.kind == "mega":
                    rec.update(path="small" if small else "big", hint=mt)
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
                outs = []
                for j, ((x, w, ids), ts) in enumerate(zip(ins, tss)):
                    if j % world == rank:
                        torch.cuda._sleep(40_000_000)
                    outs.append(arm.call(x, w, ids, max(ts) if hint else None).clone())
                torch.cuda.synchronize()
                for j, ((x, w, ids), ts, out) in enumerate(zip(ins, tss, outs)):
                    mt = max(ts) if hint else None
                    small = arm.small(mt)
                    names = (
                        (["bf16y"] if small else ["fp8y"])
                        if arm.kind == "mega"
                        else ["fp8y", "y32"]
                    )
                    refs = model.reference(x, ids, w, act, lim, alpha)
                    if arm.shared and x.shape[0] > 0:
                        sr = model.shared_ref(x)
                        refs = {
                            k: (v.bfloat16().float() + sr).bfloat16().float()
                            for k, v in refs.items()
                        }
                    rs = {
                        n: check(out, refs[n], SMALL_ROW_TOL if small else ROW_TOL)
                        for n in names
                    }
                    gat = [None] * world
                    dist.all_gather_object(gat, [ts[rank], rs])
                    best = min(names, key=lambda n: max(v[1][n][3] for v in gat))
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
                    )
                    checks.append(rec)
                    log(rank, "CHECK " + json.dumps(rec))
                    log(
                        rank,
                        f"  {arm.name:>16} skew{j} T={rec['T']}: maxrow={rec['max_row_err']} "
                        f"relL2={rec['relL2']} (ref {best}) {'PASS' if ok else 'FAIL'}",
                    )

            diag, watch = {}, []
            for ai, arm in enumerate(arms):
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
            for ti, T in enumerate(tokens):
                live = [a for a in arms if T <= a.t_max]
                if not live:
                    continue
                sets = make_inputs(
                    net, T, args.routing, rank, salt=20000 + 100 * ti, n=N_SETS
                )
                sx, sw, sids = (t.clone() for t in sets[0])
                graphs = {}
                mt = T if hint else None
                n_chain = max(1, args.chain)
                for arm in live:
                    # every layer once eagerly (compiles, per-weights tables) before the capture; the last layer's
                    # eager output is the chain check's reference
                    for layer in range(min(n_chain, n_copies)):
                        y_ref = arm.call(sx, sw, sids, mt, layer)
                    y_ref = (
                        y_ref.clone()
                        if n_chain > 1 and (n_chain - 1) % n_copies == layer
                        else None
                    )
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
                k = 0
                flush_buf = (
                    torch.empty(args.flush_mb << 20, dtype=torch.uint8, device="cuda")
                    if args.flush_mb > 0
                    else None
                )

                def replay(arm, n):
                    nonlocal k
                    ts = []
                    g = graphs[arm.name]
                    for _ in range(n):
                        s = sets[k % N_SETS]
                        k += 1
                        sx.copy_(s[0]), sw.copy_(s[1]), sids.copy_(s[2])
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
                for _ in range(args.rounds):
                    meds = {}
                    for arm in live:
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
                # the GEMM2 item of every build this arm ran (rank 0): (block_m, block_n, epi_lr, half_k), pad_skip
                g2s = sorted(
                    {
                        (k[0], k[2], k[-1])
                        for k in arm.op._builds
                        if isinstance(k[-1], tuple)
                    }
                )
                log(rank, f"BUILDS {arm.name}: (sbm, pad_skip, g2) {g2s}")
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
                f"(us, {per}: median of rounds [min-max]; ratio vs {names[0]})"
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
