#!/usr/bin/env python3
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
"""``MegaMoeInternodeOp`` (``mori.ops.mega_moe``) on 2 nodes x 8 MI355X (gfx950, ionic rails): regimes D, O and P.

Run on both nodes (16 ranks):

    torchrun --nnodes 2 --nproc-per-node 8 --node-rank <0|1> --master-addr <host> --master-port <port> \\
        tests/python/cco/test_mega_moe_internode.py --network flash [--t 1,512,1152,16384] [--bench] [--dump DIR]

Per T (``max_tokens = T`` on every rank): two eager calls agree bit for bit, a CUDA graph of the call reproduces
them on its first replay and after the timed replays, the regime served is T's, and sampled rows of every rank
match a torch reference (fp32 with the kernels' MX fp8 points emulated) at relL2 <= ``L2_TOL``. One ``RESULT``
line a T (rank 0). Then (``CASE`` lines) one call a regime with uneven per-rank T (zeros included) under one
``max_tokens``, into a poisoned ``out=``, against the reference; P's packed return and row skip against the plain
wire in bits; and the refusals. ``--bench``: 200 timed
replays a T, 3 rounds; the time of a T is the max over ranks of the per-rank median (us). ``--soak N``: N more
replays back to back before the last check. ``--dump DIR``: each rank's output of T <= 2048.

Weights and inputs: ``test_mega_moe_internode_small``'s helpers (the weight bytes taken as preshuffled; the
reference unshuffles them), with the inputs' top-k on the CPU. Under pytest (one process) only the host-side
checks run; the rest needs the 16 ranks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_mega_moe_internode_small as C  # noqa: E402

WORLD = 16
#: relL2 of the sampled rows against the reference (bf16 node sums, bf16 output)
L2_TOL = 0.01
#: relL2 with a hot expert: bf16 combine rows (fp8 ones: 0.01 and more)
HOT_TOL = 0.005
#: rows of each rank the reference recomputes (evenly spread, first and last included)
REF_ROWS = 64
#: 65, 80, 95: the D rows between the 64 and 128 buckets
T_LIST = (1, 4, 16, 32, 64, 65, 80, 95, 128, 256, 512, 768, 1024, 1536, 2048, 4096, 8192, 16384)  # fmt: skip
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


# --- inputs, weights and the reference ----------------------------------------------------------------------------


def make_inputs(
    net: str, T: int, rank: int, seed: int, device, rows=None, hot: int = -1
) -> tuple:
    """``C.make_inputs``' (x, weights, ids) with the top-k on the CPU; ``rows``: only those rows; ``hot``: an expert
    every token routes to."""
    H, _, E, K = C.SHAPES[net]
    if T == 0:
        return (
            torch.empty((0, H), dtype=torch.bfloat16, device=device),
            torch.empty((0, K), dtype=torch.float32, device=device),
            torch.empty((0, K), dtype=torch.int32, device=device),
        )
    g = torch.Generator(device=device).manual_seed(
        seed * 7919 + 17 * T + 101 * rank + 5
    )
    x = torch.randn((T, H), generator=g, device=device).bfloat16()
    r = torch.rand((T, E), generator=g, device=device)
    if hot >= 0:
        r[:, hot] = -1.0
    wts = torch.softmax(torch.randn((T, K), generator=g, device=device), dim=1)
    if rows is not None:
        x, r, wts = x[rows], r[rows], wts[rows]
    ids = torch.topk(r.cpu(), K, dim=1, largest=False, sorted=True).indices.to(
        torch.int32
    )
    return x.contiguous(), wts.contiguous(), ids.to(device).contiguous()


def _dequant(q, s, e: int, n: int, k: int, gate_up: bool) -> torch.Tensor:
    """Preshuffled MX fp4 bytes ``q`` and e8m0 ``s`` of ``e`` experts -> logical bf16 [e, n, k]."""
    from mori.ops.mega_moe.weights import _shuffle_scale, _shuffle_weight

    dev = q.device
    pw = _shuffle_weight(
        torch.arange(n * k // 2, dtype=torch.int32, device=dev).view(1, n, k // 2),
        gate_up,
    )
    ps = _shuffle_scale(
        torch.arange(n * k // 32, dtype=torch.int32, device=dev).view(n, k // 32),
        1,
        gate_up,
    )
    pw, ps = pw.flatten().long(), ps.flatten().long()
    vals = torch.tensor(_E2M1, device=dev)
    out = torch.empty((e, n, k), dtype=torch.bfloat16, device=dev)
    qv, sv = q.view(torch.uint8).view(e, -1), s.view(torch.uint8).view(e, -1)
    for i in range(e):
        b = torch.empty_like(qv[i])
        b[pw] = qv[i]
        sc = torch.empty_like(sv[i])
        sc[ps] = sv[i]
        code = torch.stack([b & 15, b >> 4], dim=-1).view(n, k).long()
        v = vals[code & 7] * (1.0 - 2.0 * (code >> 3).float())
        v = v.view(n, k // 32, 32) * torch.exp2(sc.view(n, k // 32, 1).float() - 127.0)
        out[i] = v.view(n, k).to(torch.bfloat16)  # exact: e2m1 times a power of two
    return out


def logical_weights(net: str, rank: int, seed: int, device) -> tuple:
    """This rank's experts as bf16 W1 [e, 2 I, H] (rows gate | up) and W2 [e, H, I], from make_weights' bytes."""
    H, inter, E, _ = C.SHAPES[net]
    e = E // WORLD
    w1, s1, w2, s2 = C.make_weights(net, rank, seed, device)
    return _dequant(w1, s1, e, 2 * inter, H, True), _dequant(w2, s2, e, H, inter, False)


def mx_fp8(x: torch.Tensor) -> torch.Tensor:
    """fp32 ``[..., K]`` through 1x32 MX fp8 (e4m3, e8m0 scale 2^ceil(log2(amax / 448)))."""
    shape = x.shape
    g = x.reshape(-1, shape[-1] // 32, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-100)
    s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    return ((g / s).to(torch.float8_e4m3fn).float() * s).reshape(shape)


def act_ref(net: str, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    from mori.ops.mega_moe.internode.op import NETWORKS, SITU, SWIGLU_ALPHA

    n = NETWORKS[net]
    lim = n["swiglu_limit"]
    if lim > 0:
        gate, up = gate.clamp(max=lim), up.clamp(-lim, lim)
    if n["act"] == "situv2":
        b, lb = SITU
        return b * torch.tanh(gate / b) * torch.sigmoid(gate) * lb * torch.tanh(up / lb)
    if n["act"] == "swigluoai":
        return gate * torch.sigmoid(SWIGLU_ALPHA * gate) * (up + 1.0)
    return F.silu(gate) * up


def ref_rows(T: int) -> torch.Tensor:
    """The rows of a T-row rank the reference recomputes."""
    if T == 0:
        return torch.zeros(0, dtype=torch.long)
    return torch.linspace(0, T - 1, min(T, REF_ROWS)).round().long().unique()


def reference(
    net: str, Ts, rank: int, W1, W2, seed: int, device, hot: int = -1
) -> torch.Tensor:
    """This rank's ``ref_rows`` of the layer: every rank's sampled rows through this rank's experts, summed over
    the ranks (gloo all-reduce)."""
    import torch.distributed as dist

    H, inter, E, _ = C.SHAPES[net]
    e = E // WORLD
    smax = max(len(ref_rows(t)) for t in Ts)
    out = torch.zeros((WORLD, max(smax, 1), H), device=device)
    for src in range(WORLD):
        rows = ref_rows(Ts[src])
        if not len(rows):
            continue
        x, wts, ids = make_inputs(net, Ts[src], src, seed, device, rows.to(device), hot)
        xq = mx_fp8(x.float())
        for le in range(e):
            t, k = (ids == rank * e + le).nonzero(as_tuple=True)
            if t.numel() == 0:
                continue
            h = xq[t] @ W1[le].float().T
            a = mx_fp8(act_ref(net, h[:, :inter], h[:, inter:]))
            out[src].index_add_(0, t, (a @ W2[le].float().T) * wts[t, k, None])
    host = out.cpu()
    dist.all_reduce(host)
    return host[rank, : len(ref_rows(Ts[rank]))].to(device)


def rel_l2(y: torch.Tensor, ref: torch.Tensor, T: int) -> tuple:
    """(relL2 over all ranks, worst row's relative error on this rank) of the sampled rows."""
    import torch.distributed as dist

    got = y[ref_rows(T).to(y.device)].float() if T else ref
    d = torch.tensor(
        [float((got - ref).square().sum()), float(ref.square().sum())],
        dtype=torch.float64,
    )
    dist.all_reduce(d)
    row = 0.0
    if T:
        row = float(((got - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-6)).max())
    return float((d[0] / max(float(d[1]), 1e-30)) ** 0.5), row


def uneven_ts(n: int) -> tuple:
    """Every rank's T of the uneven call of ``max_tokens`` n (zeros, ones, n)."""
    return (n, 1, 0, 17, n // 2, 3, n - 1, min(128, n), 0, n, 5, n // 3, 2, n - 7, 64, 1)  # fmt: skip


# --- the shared expert --------------------------------------------------------------------------------------------

#: (weight format, scale block: rows and columns, 1 = 1x32, quant group of x and the activation) by network and dtype
SH_FMT = {
    ("flash", "fp8"): (32, 32),
    ("v4_pro", "fp8"): (128, 128),
    ("m3", "fp8"): (1, 32),
    ("m3", "fp4"): (1, 32),
}
#: relL2 of the shared expert's rows alone against the reference (fp4 weights agree in bits; the fp8 MFMA's sums round
#: a few bf16 values another way)
SH_TOL = {"fp8": 5e-3, "fp4": 1e-6, "bf16": 1e-3}


def _fp8_block(w, b: int) -> tuple:
    """fp32 ``[R, C]`` -> (e4m3 values, e8m0 codes of b x b blocks (b 1: 1x32), the dequantised fp32)."""
    R, C = w.shape
    rb, cb = (b, b) if b > 1 else (1, 32)
    a = w.view(R // rb, rb, C // cb, cb).abs().amax((1, 3)).clamp_min(2.0**-100)
    e = torch.ceil(torch.log2(a / 448.0)).clamp(-127, 127)
    s = torch.exp2(e).repeat_interleave(rb, 0).repeat_interleave(cb, 1)
    q = (w / s).to(torch.float8_e4m3fn)
    return q, (e + 127).to(torch.uint8), q.float() * s


def _fp4_1x32(w) -> tuple:
    """fp32 ``[R, C]`` -> (e2m1 pairs ``[R, C / 2]``, lower K low, e8m0 1x32 codes, the dequantised fp32)."""
    R, C = w.shape
    grid = torch.tensor(_E2M1, device=w.device)
    v = w.view(R, C // 32, 32)
    a = v.abs().amax(-1, keepdim=True).clamp_min(2.0**-100)
    e = (torch.floor(torch.log2(a)) - 2).clamp(-127, 127)
    v = v / torch.exp2(e)
    i = torch.bucketize(v.abs().clamp(max=6.0), (grid[1:] + grid[:-1]) / 2)
    d = (grid[i] * torch.sign(v) * torch.exp2(e)).view(R, C)
    code = (i | ((v < 0).to(i.dtype) << 3)).to(torch.uint8).view(R, C)
    q = code[:, 0::2] | (code[:, 1::2] << 4)
    return q.contiguous(), (e + 127).to(torch.uint8).view(R, C // 32), d


def make_shared(net: str, fmt: str, seed: int, device) -> tuple:
    """(the op's shared weights, W1 fp32 [2 I, H] (gate | up), W2 fp32 [H, I]) in the checkpoint's format: values like
    the checkpoints' (std 0.024), one gate / up row in 16 eight times as large, so the clamps are hit.
    """
    from mori.ops.mega_moe import preshuffle_shared_weights

    H, inter, _, _ = C.SHAPES[net]
    g = torch.Generator(device=device).manual_seed(seed * 7919 + 77)
    w1 = torch.randn((2 * inter, H), generator=g, device=device) * 0.024
    w2 = torch.randn((H, inter), generator=g, device=device) * 0.024
    w1[::16] *= 8
    block, _ = SH_FMT[net, fmt]
    (q1, s1, d1), (q2, s2, d2) = (
        _fp4_1x32(w) if fmt == "fp4" else _fp8_block(w, block) for w in (w1, w2)
    )
    return preshuffle_shared_weights(q1, s1, q2, s2), d1, d2


def _act_quant(x, fmt: str, group: int) -> torch.Tensor:
    """fp32 rows through MX fp8 (groups of ``group``) or fp4 (32), scale 2^ceil(log2(amax / max))."""
    v = x.reshape(x.shape[0], -1, group)
    a = v.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    s = torch.exp2(torch.ceil(torch.log2(a / (6.0 if fmt == "fp4" else 448.0))))
    if fmt == "fp8":
        return ((v / s).to(torch.float8_e4m3fn).float() * s).reshape(x.shape)
    grid = torch.tensor(_E2M1, device=x.device)
    u, mid = (v / s).abs(), (grid[1:] + grid[:-1]) / 2
    i = torch.bucketize(u, mid)
    tie = (i < 7) & (u == mid[i.clamp(max=6)]) & (i % 2 == 1)
    i = torch.where(tie, i + 1, i).clamp(max=7)
    return (grid[i] * torch.sign(v) * s).reshape(x.shape)


def shared_ref(net: str, fmt: str, x, d1, d2) -> torch.Tensor:
    """The shared expert's bf16 output of bf16 rows ``x``, with the kernels' rounding points."""
    inter = C.SHAPES[net][1]
    _, group = SH_FMT[net, fmt]
    h = (_act_quant(x.float(), fmt, group) @ d1.T).bfloat16().float()
    a = act_ref(net, h[:, :inter], h[:, inter:]).bfloat16().float()
    return (_act_quant(a, fmt, group) @ d2.T).bfloat16()


def shared_rows(op, x, w) -> torch.Tensor:
    """The shared expert of bf16 rows ``x`` by the big path's launch (an op with node instances)."""
    out = torch.empty_like(x)
    node = next((n for n in op._nodes if len(x) <= n.max_tok), op._nodes[-1])
    if len(x):
        node.run_shared(x, out, w)
    return out


def shared_cases(op, net: str, W, seed: int, rank: int, device) -> dict:
    """Regime D with a fused shared expert, bit for bit against the same op without it ``.add_`` the shared rows of
    the big path's launch: row counts of different runtimes in turn (tokens uneven, zeros included), two layers and
    (m3) both weight formats through ``expert_weights=``, one graph of four calls; and the shared rows alone
    (``SharedNode.launch``). Returns {case: ok}."""
    layers = []
    for i, fmt in enumerate([f for n, f in SH_FMT if n == net]):
        layers += [
            W._replace(shared=make_shared(net, fmt, seed + 7 * i + j, device)[0])
            for j in range(2)
        ]
    from mori.ops.mega_moe.internode.op import d_max

    inter, last = op.shared_inter, min(op.d_rows, d_max(net, True))

    def call(i, n, **kw):
        t = min(n, uneven_ts(n)[(rank + i) % WORLD])
        x, wts, ids = make_inputs(net, t, rank, seed + i, device)
        w = layers[i % len(layers)]
        return x, w, op(x, wts, ids, max_tokens=n, expert_weights=w, **kw)

    def want(i, n):
        op.shared_inter = 0
        x, w, y = call(i, n)
        op.shared_inter = inter
        return y.clone().add_(shared_rows(op, x, w))

    counts = [n for n in (16, 100, last, 40, last // 2, 200, 16) if n <= last]
    ref = [want(i, n) for i, n in enumerate(counts)]
    got = [call(i, n)[2].clone() for i, n in enumerate(counts)]
    res = {"counts": all(C.bits_eq(a, b) for a, b in zip(got, ref))}
    n = 24
    ref = [want(i, n) for i in range(4)]
    out = [torch.empty_like(r) for r in ref]
    for i in range(4):
        call(i, n, out=out[i])
    torch.cuda.synchronize()
    res["layers"] = all(C.bits_eq(a, b) for a, b in zip(out, ref))
    [o.zero_() for o in out]
    ins = [make_inputs(net, len(out[i]), rank, seed + i, device) for i in range(4)]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i, (x, wts, ids) in enumerate(ins):
            op(
                x,
                wts,
                ids,
                max_tokens=n,
                expert_weights=layers[i % len(layers)],
                out=out[i],
            )
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    res["graph"] = all(C.bits_eq(a, b) for a, b in zip(out, ref))
    # the same tiles as launches of their own, up to 1024 rows
    same = []
    for i, n in enumerate((1, 40, 200, 700, 1024)):
        x, w = make_inputs(net, n, rank, seed + i, device)[0], layers[i % len(layers)]
        y = torch.empty_like(x)
        op._small.sh.launch(x, y, w.shared)
        same.append(C.bits_eq(y, shared_rows(op, x, w)))
    res["launch"] = all(same)
    return res


# k3: a BF16 shared expert on its own rows, a second output


def make_shared2(net: str, seed: int, device) -> tuple:
    """(the op's shared weights, W1 fp32 [2 I, H] (gate | up), W2 fp32 [H, I]) in BF16, values as ``make_shared``'s."""
    from mori.ops.mega_moe import preshuffle_shared_weights
    from mori.ops.mega_moe.internode.op import SHARED2

    H, inter = SHARED2[net]
    g = torch.Generator(device=device).manual_seed(seed * 7919 + 77)
    w1 = torch.randn((2 * inter, H), generator=g, device=device) * 0.024
    w2 = torch.randn((H, inter), generator=g, device=device) * 0.024
    w1[::16] *= 8
    w1, w2 = w1.bfloat16(), w2.bfloat16()
    return preshuffle_shared_weights(w1, None, w2, None), w1.float(), w2.float()


def shared2_x(net: str, T: int, rank: int, seed: int, device) -> torch.Tensor:
    from mori.ops.mega_moe.internode.op import SHARED2

    g = torch.Generator(device=device).manual_seed(
        seed * 7919 + 19 * T + 103 * rank + 7
    )
    return torch.randn((T, SHARED2[net][0]), generator=g, device=device).bfloat16()


def shared2_err(net: str, x, y, d1, d2) -> float:
    """relL2 of the shared rows ``y`` of ``x``, every rank's together, against the reference (512 rows at a time). One bf16
    rounding of a saturated activation value the other way is 5e-4 of a row, so a rank's one or two rows say little.
    """
    inter, d, r = d2.shape[1], 0.0, 0.0
    for a in range(0, x.shape[0], 512):
        h = (x[a : a + 512].float() @ d1.T).bfloat16().float()
        q = act_ref(net, h[:, :inter], h[:, inter:]).bfloat16().float()
        ref = (q @ d2.T).bfloat16().float()
        d += float((y[a : a + 512].float() - ref).square().sum())
        r += float(ref.square().sum())
    if torch.distributed.is_initialized():
        v = torch.tensor([d, r], dtype=torch.float64)
        torch.distributed.all_reduce(v)
        d, r = v.tolist()
    return (d / max(r, 1e-30)) ** 0.5


def shared2_cases(op, net: str, W, seed: int, rank: int, device) -> dict:
    """k3's shared expert over row counts of different regimes and runtimes in turn (tokens uneven, zeros included) and
    two layers: the routed rows against the same op without it (bits), the shared rows against the reference; then the
    same calls back to back in one graph. Returns {case: ok}."""
    layers = [make_shared2(net, seed + 7 * j, device) for j in range(2)]
    counts = [n for n in (16, 100, 256, 40, 1024, 200, 16) if n <= op.m_max]

    def call(i, n, **kw):
        t = min(n, uneven_ts(n)[(rank + i) % WORLD])
        x, wts, ids = make_inputs(net, t, rank, seed + i, device)
        sx, (sw, d1, d2) = shared2_x(net, t, rank, seed + i, device), layers[i % 2]
        y = op(
            x,
            wts,
            ids,
            max_tokens=n,
            expert_weights=W._replace(shared=sw),
            shared_x=sx,
            **kw,
        )
        two, op.shared2 = op.shared2, None
        y = _clone(y)
        r = op(x, wts, ids, max_tokens=n).clone()
        op.shared2 = two
        err = shared2_err(net, sx, y[1], d1, d2)  # collective
        return C.bits_eq(y[0], r) and err <= SH_TOL["bf16"], y

    got = [call(i, n) for i, n in enumerate(counts)]
    res = {"counts": all(ok for ok, _ in got)}
    n, ins = 24, []
    ref = [call(i, n) for i in range(4)]
    for i in range(4):
        t = min(n, uneven_ts(n)[(rank + i) % WORLD])
        x, wts, ids = make_inputs(net, t, rank, seed + i, device)
        w, sx = W._replace(shared=layers[i % 2][0]), shared2_x(
            net, t, rank, seed + i, device
        )
        o = _clone(ref[i][1])
        [v.zero_() for v in o]
        ins.append(
            (
                x,
                wts,
                ids,
                dict(expert_weights=w, shared_x=sx, out=o[0], shared_out=o[1]),
            )
        )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for x, wts, ids, kw in ins:
            op(x, wts, ids, max_tokens=n, **kw)
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    res["graph"] = all(
        ok and _same(y, (kw["out"], kw["shared_out"]))
        for (ok, y), (*_, kw) in zip(ref, ins)
    )
    return res


# --- several row counts -------------------------------------------------------------------------------------------


def _calls(op, net: str, rank: int, seed: int, device) -> tuple:
    """(inputs(n, i) of row count n, call(inputs, n, out=None)) of an op, k3's shared expert (a second input and output)
    included; ``out``: a list of buffers."""
    two = getattr(op, "shared2", None)

    def new(n, i):
        ins = make_inputs(net, n, rank, seed + 31 * i, device)
        return (*ins, shared2_x(net, n, rank, seed + 31 * i, device)) if two else ins

    def call(ins, n, out=None):
        kw = dict(zip(("out", "shared_out"), out or ()))
        if two:
            kw["shared_x"] = ins[3]
        return _tup(op(*ins[:3], max_tokens=n, **kw))

    return new, call


def check_graphs(op, net: str, ns, rank: int, seed: int, device) -> bool:
    """A graph a row count, captured one after another, then replayed in changing orders, each round with new inputs
    and into poisoned outputs: every replay gives the eager call's bits."""
    new, call = _calls(op, net, rank, seed, device)
    buf = {n: [t.clone() for t in new(n, 0)] for n in ns}
    out = {n: _clone(call(buf[n], n)) for n in ns}
    graphs = {}
    for n in ns:
        graphs[n] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[n]):
            call(buf[n], n, out[n])
    ok = True
    for i in range(1, 4):
        ref = {}
        for n in ns:
            ins = new(n, i)
            ref[n] = _clone(call(ins, n))
            for b, t in zip(buf[n], ins):
                b.copy_(t)
            _poison(out[n])
        order = list(ns[i % len(ns) :]) + list(ns[: i % len(ns)])
        for n in order[:: 1 if i % 2 else -1]:
            graphs[n].replay()
        torch.cuda.synchronize()
        ok = ok and all(_same(out[n], ref[n]) for n in ns)
    return ok


def check_late(op, net: str, ns, rank: int, seed: int, device) -> tuple:
    """Regime D with the exchange's words posted ahead of their rows (what relaxed ordering may show the reader): the
    bits of the ordered exchange, new inputs a call. Returns (that, the late reads counted).
    """
    import functools

    from mori.ops.mega_moe.internode import legs

    build, sn, ok = legs.build_dual_lv, op._small, True
    before, (new, call) = int(sn.late[1]), _calls(op, net, rank, seed, device)
    for n in ns:
        ins = [new(n, i) for i in range(3)]
        ref = [_clone(call(v, n)) for v in ins]
        legs.build_dual_lv = functools.partial(build, fault=True)
        try:
            got = [_clone(call(v, n)) for v in ins]
        finally:
            legs.build_dual_lv = build
        torch.cuda.synchronize()
        ok = ok and all(_same(a, b) for a, b in zip(got, ref))
    return ok, int(sn.late[1]) - before


def check_plans(op, net: str, ns, rank: int, seed: int, device) -> bool:
    """Regime P: other steps of the same rows give the same bits, every row of them."""
    ok, (new, call) = True, _calls(op, net, rank, seed, device)
    for n in ns:
        ins = new(n, 0)
        y = _clone(call(ins, n))
        a, sh = n // 192 * 64, (("s", n),) if op.shared_inter else ()
        if getattr(op, "shared2", None):
            sh = (("w", 32),)
        for steps in (
            (("r", n), ("o", n)),
            (("o", a), ("r", n - a), ("r", a), ("o", n - a)),
        ):
            if max(r for _, r in steps) > min(4096, op.node_m_max[0]):
                continue
            op._plans = {n: sh + steps}
            ok = ok and _same(call(ins, n), y)
            torch.cuda.synchronize()
        op._plans = {}
    return ok


# --- one T: eager, graph, timing ----------------------------------------------------------------------------------


def _tup(y) -> tuple:
    return y if isinstance(y, tuple) else (y,)


def _clone(y):
    return tuple(v.clone() for v in y) if isinstance(y, tuple) else y.clone()


def _poison(y) -> None:
    for v in _tup(y):
        v.fill_(float("nan"))


def _same(a, b) -> bool:
    return all(C.bits_eq(u, v) for u, v in zip(_tup(a), _tup(b)))


def _replays(g, iters: int) -> list:
    """Times (us) of ``iters`` replays, each waited for."""
    b, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    v = []
    for _ in range(iters):
        b.record()
        g.replay()
        e.record()
        e.synchronize()
        v.append(b.elapsed_time(e) * 1000.0)
    return v


def run_point(
    call, barrier, gather, iters: int, soak: int = 0, chain: int = 0
) -> tuple:
    """Eager twice, then a CUDA graph of ``call`` (a tensor or a tuple; replayed once, ``iters`` timed, ``soak``
    back to back, checked again). ``chain``: then a graph of that many calls back to back (as the layers of a model),
    its time a call. Returns (first eager output, record): every rank's verdicts summed, the mean and the max over
    ranks of the per-rank median."""
    y1 = _clone(call())
    torch.cuda.synchronize()
    y2 = _clone(call())
    torch.cuda.synchronize()
    eager_eq = _same(y1, y2)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            call()
    s.synchronize()
    barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        out = call()
    torch.cuda.synchronize()
    _poison(out)
    g.replay()
    torch.cuda.synchronize()
    graph_eq = _same(out, y1)
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    barrier()
    v = _replays(g, iters)
    for _ in range(soak):
        g.replay()
    _poison(out)
    g.replay()
    torch.cuda.synchronize()
    barrier()
    stable = _same(out, y1)
    del g
    chain_us = 0.0
    if chain:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(chain):
                out = call()
        torch.cuda.synchronize()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        barrier()
        c = sorted(_replays(g, max(iters // 4, 10)))
        chain_us = c[len(c) // 2] / chain
        barrier()
        stable = stable and _same(out, y1)
        del g
    med = sorted(v)[len(v) // 2]
    mean = sum(v[len(v) // 5 :]) / len(v[len(v) // 5 :])
    allr = gather(
        [
            float(eager_eq),
            float(graph_eq),
            float(stable),
            mean,
            med,
            float(sum(C.digest(v) for v in _tup(y1))),
            chain_us,
        ]
    )
    rec = dict(
        eager_eq=int(sum(r[0] for r in allr)),
        graph_eq=int(sum(r[1] for r in allr)),
        stable=int(sum(r[2] for r in allr)),
        mean_us=round(sum(r[3] for r in allr) / len(allr), 1),
        us=round(max(r[4] for r in allr), 1),
        digests=[int(r[5]) for r in allr],
    )
    if chain:
        rec["chain_us"] = round(max(r[6] for r in allr), 1)
    return y1, rec


# --- P's packed return and row skip -------------------------------------------------------------------------------


def spread_weights(net: str, W, lo: int, hi: int, every: int, device):
    """``W`` with every ``every``-th output column scaled by 2^[lo, hi]: exponent spreads inside the packed groups."""
    from mori.ops.mega_moe.weights import _shuffle_scale

    H, inter, E, _ = C.SHAPES[net]
    e, S = E // WORLD, inter // 32
    ps = torch.arange(H * S, dtype=torch.int32, device=device).view(H, S)
    ps = _shuffle_scale(ps, 1, False).flatten().long()
    g = torch.Generator(device=device).manual_seed(9)
    off = torch.randint(lo, hi + 1, (H, 1), generator=g, device=device)
    off *= torch.arange(H, device=device)[:, None] % every == 0
    s = W.w2_scale.view(torch.uint8).view(e, -1).int() + off.expand(H, S).flatten()[ps]
    return W._replace(w2_scale=s.clamp(1, 254).to(torch.uint8).view(-1).contiguous())


def wire_cases(net: str, n: int, rank: int, W, seed: int, device):
    """(name, x, weights, ids, op weights) of P calls of ``max_tokens`` n: what the packed return and the row skip
    have to get right."""
    E = C.SHAPES[net][2]
    x, wts, ids = make_inputs(net, n, rank, seed, device)
    yield "random", x, wts, ids, None
    yield "uneven", *make_inputs(net, uneven_ts(n)[rank], rank, seed, device), None
    g = torch.Generator(device=device).manual_seed(rank)
    e = torch.randint(-60, 61, (n, 1), generator=g, device=device).float()
    v = x.float() * torch.exp2(e)
    v[::7] = 0
    v[1::7] *= 2.0**-130  # denormal rows
    v[2::14, 5], v[3::14, 9], v[4::14, 3] = float("inf"), float("nan"), -float("inf")
    v[5::7, 100] *= 2.0**30
    yield "x", v.bfloat16(), wts, ids, None
    yield "spread", x, wts, ids, spread_weights(net, W, -20, 20, 1, device)
    yield "columns", x, wts, ids, spread_weights(net, W, 9, 14, 160, device)
    lo, half = rank // 8 * (E // 2), E // 2
    third = torch.arange(n, device=device)[:, None] % 3 == 0
    yield "own node", x, wts, (ids % half + lo).contiguous(), None
    yield "peer node", x, wts, (ids % half + half - lo).contiguous(), None
    yield "none", x, wts, torch.full_like(ids, -1), None
    yield "mixed", x, wts, torch.where(third, ids % half + lo, ids).contiguous(), None


def wire_check(op, net: str, n: int, rank: int, W, seed: int, device) -> list:
    """The names of :func:`wire_cases` whose outputs, eager or replayed from one graph, differ in a bit from the plain
    wire's (``op._wires``)."""
    plain, bad, refs = (False, False, False), [], {}
    cases = list(wire_cases(net, n, rank, W, seed, device))
    two = getattr(op, "shared2", None)
    sx = shared2_x(net, n, rank, seed, device) if two else None

    def run(x, wts, ids, **kw):  # the routed rows
        if two:
            return op(x, wts, ids, max_tokens=n, shared_x=sx[: len(x)], **kw)[0]
        return op(x, wts, ids, max_tokens=n, **kw)

    for wires in (plain, (True, False, True), (True, True, True)):
        op._wires = wires
        for name, x, wts, ids, w in cases:
            y = run(x, wts, ids, expert_weights=w).clone()
            if not C.bits_eq(refs.setdefault(name, y), y):
                bad.append(f"{name} {wires}")
    buf = [t.clone() for t in cases[0][1:4]]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    torch.cuda.synchronize()
    torch.distributed.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        out = run(*buf)
    op._wires = None
    torch.cuda.synchronize()
    torch.distributed.barrier()
    for name, *inp, w in cases:
        if w is None and name != "uneven":  # the same replays on every rank
            for d, t in zip(buf, inp):
                d.copy_(t)
            g.replay()
            if not C.bits_eq(refs[name], out):
                bad.append(f"{name} graph")
    torch.cuda.synchronize()
    del g
    return bad


# --- host-side checks (no GPU run) --------------------------------------------------------------------------------


def check_host() -> list:
    """Regime / plan rules and the refusals that need no communicator. Returns the failures."""
    from mori.ops.mega_moe.internode import op as I

    bad = []

    def want(cond, what):
        if not cond:
            bad.append(what)

    for net, sh, d, o, p in (  # sh: with the shared expert; o == d: no O
        ("flash", False, 1536, 1536, 16384),
        ("m3", False, 1024, 1024, 16384),
        ("v4_pro", False, 1024, 1024, 16384),
        ("k3", False, 512, 1536, 16384),
        ("flash", True, 1024, 1024, 16384),
        ("m3", True, 1024, 1024, 16384),
        ("v4_pro", True, 1024, 1024, 16384),
    ):
        nxt = "O" if o > d else "P"
        want(
            I.regime_of(net, d, sh) == "D" and I.regime_of(net, d + 1, sh) == nxt,
            f"{net} D/{nxt} at {d}",
        )
        want(
            I.regime_of(net, o, sh) != "P" and I.regime_of(net, o + 1, sh) == "P",
            f"{net} O/P at {o}",
        )
        want(I.P_MAX == p, f"{net} P max {p}")
    for (
        net
    ) in (
        C.SHAPES
    ):  # every plan covers the relayed, own and shared rows once, relayed parts first
        for n in (
            max(I.d_max(net), I.O_MAX.get(net, 0)) + 1,
            2048,
            4096,
            5000,
            I.P_MAX,
        ):
            for sh in (False, True):
                st = I.pipe_plan(net, n, sh)
                own = sum(s[1] for s in st if s[0][0] == "o")
                shr = sum(s[-1] for s in st if s[0] in ("s", "os"))
                rel = [s[1] for s in st if s[0] == "r"]
                own2 = net in I.SHARED2  # the shared expert has steps of its own
                want(
                    (sum(rel), own, shr) == (n, n, n * (sh and not own2)),
                    f"{net} {n} rows {st}",
                )
                want(min(min(s[1:]) for s in st) > 0, f"{net} {n} empty step {st}")
                want(not (sh and own2) or st[-1] == ("w", 32), f"{net} {n} plan {st}")
                want(len(rel) <= 4, f"{net} {n} parts {st}")
    want(
        I.pipe_plan("flash", 4096) == (("r", 1536), ("r", 2560), ("o", 4096)),
        "flash 4096",
    )
    want(I._sizes("flash", 16384) == (1536, (4096, 8192), 0), "flash sizes")
    want(I._sizes("k3", 8192) == (512, (4096, 0), 2048), "k3 sizes")
    want(I._sizes("k3", 8192, False) == (512, (4096, 0), 1536), "k3 sizes, routed only")
    want(
        [I.regime_of("k3", n, True) for n in (384, 385, 2048, 2049)]
        == ["D", "O", "O", "P"],
        "k3 regimes with the shared expert",
    )
    want(I._sizes("m3", 2048) == (1024, (2048, 0), 0), "m3 2048 sizes")
    want(I._sizes("v4_pro", 1024) == (1024, (0, 0), 0), "v4_pro 1024 sizes")
    want(I._sizes("v4_pro", 1024, False) == (1024, (0, 0), 0), "v4_pro D only")
    from mori.ops.mega_moe import op as M
    from mori.ops.mega_moe._vendor.small import config as S

    one_node = {(k[2], k[3]): v for k, v in S.SH_FORMAT.items()}
    for k, v in M._SH_NODE_FORMAT.items():
        want(one_node[k[2], k[3]] == v, f"shared format of {k}")
    H, inter, E, K = C.SHAPES["flash"]
    base = dict(experts=E, topk=K, hidden=H, inter=inter, m_max=1024, swiglu_limit=10.0)
    cases = (
        (dict(base, experts=256), ValueError, "other shape"),
        (dict(base, shared_inter=inter // 2), ValueError, "shared_inter"),
        (dict(base, act="swigluoai"), ValueError, "act"),
        (dict(base, swiglu_limit=7.0), ValueError, "swiglu_limit"),
        (dict(base, m_max=16385), NotImplementedError, "m_max over 16384"),
        (dict(base, m_max=0), ValueError, "m_max 0"),
    )
    H3, i3, E3, K3 = C.SHAPES["k3"]
    k3 = dict(
        experts=E3,
        topk=K3,
        hidden=H3,
        inter=i3,
        act="situv2",
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )
    cases += (
        (dict(k3, m_max=16385), NotImplementedError, "k3 m_max over 16384"),
        (dict(k3, m_max=64, shared_inter=i3), ValueError, "k3 shared in the sum"),
        (dict(k3, m_max=64, shared_inter=6144), ValueError, "k3 no shared_hidden"),
        (dict(base, shared_inter=inter, shared_hidden=H), ValueError, "shared_hidden"),
    )
    for kw, exc, what in cases:
        try:
            I.MegaMoeInternodeOp(None, None, **kw)
            bad.append(f"refusal {what}: nothing raised")
        except exc:
            pass
        except Exception as ex:  # noqa: BLE001
            bad.append(f"refusal {what}: {type(ex).__name__} {ex}")
    return bad


# --- the 16-rank run ----------------------------------------------------------------------------------------------


def main(argv=None) -> int:
    import torch.distributed as dist

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--network", choices=sorted(C.SHAPES), default="flash")
    ap.add_argument("--t", default=",".join(map(str, T_LIST)))
    ap.add_argument("--m-max", type=int, default=0, help="0: 16384")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument(
        "--iters", type=int, default=0, help="timed replays a T (0: 30, --bench 200)"
    )
    ap.add_argument(
        "--rounds", type=int, default=0, help="rounds over the T list (0: 1, --bench 3)"
    )
    ap.add_argument("--bench", action="store_true")
    ap.add_argument(
        "--soak",
        type=int,
        default=0,
        help="back-to-back replays a T after the timed ones",
    )
    ap.add_argument(
        "--chain", type=int, default=0, help="also time N calls back to back in a graph"
    )
    ap.add_argument(
        "--no-ref", action="store_true", help="skip the reference (timing rounds)"
    )
    ap.add_argument("--no-uneven", action="store_true")
    ap.add_argument("--dump", default="")
    ap.add_argument("--arm", default="B")
    ap.add_argument(
        "--shared",
        default="",
        help="the fused shared expert's weight dtype (fp8; m3 also fp4; k3: bf16, a second output); '': routed only",
    )
    a = ap.parse_args(argv)
    iters = a.iters or (200 if a.bench else 30)
    rounds = a.rounds or (3 if a.bench else 1)
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("gloo")
    grank, world = dist.get_rank(), dist.get_world_size()
    if world != WORLD or int(os.environ.get("LOCAL_WORLD_SIZE", 8)) != 8:
        raise SystemExit("needs 2 nodes x 8 ranks")

    from mori.ops.mega_moe import MegaMoeInternodeOp, MegaMoeWeights
    from mori.ops.mega_moe.internode import op as I
    from mori.ops.mega_moe.internode.op import NETWORKS, P_MAX, SHARED2, SITU

    net = a.network
    H, inter, E, K = C.SHAPES[net]
    spec = NETWORKS[net]
    m_max = a.m_max or P_MAX
    shape = dict(experts=E, topk=K, hidden=H, inter=inter)
    akw = dict(act=spec["act"], swiglu_limit=spec["swiglu_limit"] or None)
    if spec["act"] == "situv2":
        akw.update(situ_beta=SITU[0], situ_linear_beta=SITU[1])
    ts = [t for t in (int(v) for v in a.t.split(",") if v) if t <= m_max]

    def gather(vals):
        t = torch.tensor(vals, dtype=torch.float64)
        out = [torch.empty_like(t) for _ in range(world)]
        dist.all_gather(out, t)
        return [u.tolist() for u in out]

    def emit(kind, rec):
        if grank == 0:
            print(f"{kind} " + json.dumps(rec), flush=True)

    bad = []
    host = check_host()
    emit("CASE", dict(case="host", net=net, ok=not host, failures=host))
    bad += host
    nv, rv = MegaMoeInternodeOp.vmm_bytes_for(WORLD, **shape, m_max=m_max)
    node_comm, rail_comm = MegaMoeInternodeOp.init_communicators(**shape, m_max=m_max)
    W = MegaMoeWeights.from_aiter(*C.make_weights(net, grank, a.seed, dev))
    W1, W2 = (None, None) if a.no_ref else logical_weights(net, grank, a.seed, dev)
    routed, two = {}, False
    if a.shared:
        two = a.shared == "bf16"
        sw, D1, D2 = (
            make_shared2(net, a.seed, dev)
            if two
            else make_shared(net, a.shared, a.seed, dev)
        )
        if not a.no_ref:  # the routed-only op's outputs first
            op = MegaMoeInternodeOp(
                node_comm, rail_comm, **shape, m_max=m_max, expert_weights=W, **akw
            )
            for T in ts:
                x, wts, ids = make_inputs(net, T, grank, a.seed, dev)
                if not two and I.regime_of(net, T, True) == "P":
                    # the shared call's regime: D and P round a few activation values another way
                    op._plans = {T: I.pipe_plan(net, T)}
                routed[T] = op(x, wts, ids, max_tokens=T).clone()
                op._plans = {}
            torch.cuda.synchronize()
            op.close()
        W = W._replace(shared=sw)
        akw["shared_inter"] = inter
        if two:
            akw.update(zip(("shared_hidden", "shared_inter"), SHARED2[net]))
    op = MegaMoeInternodeOp(
        node_comm,
        rail_comm,
        **shape,
        m_max=m_max,
        expert_weights=W,
        **akw,
    )
    st = op.stats()
    emit(
        "INFO",
        dict(
            net=net,
            m_max=m_max,
            vmm_mib=[nv >> 20, rv >> 20],
            d_rows=op.d_rows,
            node_m_max=st["node_m_max"],
        ),
    )
    op.self_test()
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
    for rnd in range(rounds):
        for T in ts:
            x, wts, ids = make_inputs(net, T, grank, a.seed, dev)
            op.stats()
            skw = dict(shared_x=shared2_x(net, T, grank, a.seed, dev)) if two else {}
            y, rec = run_point(
                lambda: op(x, wts, ids, max_tokens=T, **skw),
                dist.barrier,
                gather,
                iters,
                a.soak,
                a.chain,
            )
            y, ys = y if two else (y, None)
            reg = op.regime_of(T)
            calls = op.stats()["calls"]
            served = calls[reg] > 0 and sum(calls.values()) == calls[reg]
            rec = dict(
                arm=a.arm,
                net=net,
                T=T,
                regime=reg,
                round=rnd,
                served=served,
                replays=iters + a.soak + 11,
                **rec,
            )
            ok = served and rec["eager_eq"] == rec["graph_eq"] == rec["stable"] == WORLD
            if two and rnd == 0 and not a.no_ref:
                # the shared rows against the reference; the routed output = the routed-only op's, in bits
                e = shared2_err(net, skw["shared_x"], ys, D1, D2)
                allr = gather([e, float(C.bits_eq(y, routed[T]))])
                rec.update(
                    shL2=round(max(r[0] for r in allr), 6),
                    routed_eq=int(sum(r[1] for r in allr)),
                )
                ok = ok and rec["shL2"] <= SH_TOL["bf16"] and rec["routed_eq"] == WORLD
            elif a.shared and rnd == 0 and not a.no_ref:
                # the shared rows alone against the reference; the output = the routed-only op's + these rows, in bits
                if op._nodes:
                    sh = shared_rows(op, x, W)
                else:  # D only: the call's own rows
                    sh = op._small.sh.rows(T, a.shared == "fp4").clone()
                rr = ref_rows(T).to(dev)
                sr = shared_ref(net, a.shared, x[rr], D1, D2).float()
                e = float((sh[rr].float() - sr).norm() / sr.norm())
                same = C.bits_eq(y, routed[T].clone().add_(sh))
                off = float((y != routed[T] + sh).float().mean())
                allr = gather([e, float(same), off])
                rec.update(
                    shL2=round(max(r[0] for r in allr), 6),
                    sum_eq=int(sum(r[1] for r in allr)),
                    sum_off=round(max(r[2] for r in allr), 6),
                )
                ok = ok and max(r[0] for r in allr) <= SH_TOL[a.shared]
                ok = ok and all(r[1] for r in allr)
            if rnd == 0 and not a.no_ref:
                ref = reference(net, [T] * WORLD, grank, W1, W2, a.seed, dev)
                if a.shared and not two:
                    ref = ref + shared_ref(
                        net, a.shared, x[ref_rows(T).to(dev)], D1, D2
                    )
                l2, row = rel_l2(y, ref, T)
                rec.update(
                    relL2=round(l2, 5),
                    row_max=round(max(r[0] for r in gather([row])), 4),
                )
                ok = ok and l2 <= L2_TOL
            if rnd == 0 and a.dump and T <= 2048:
                torch.save(y.cpu(), f"{a.dump}/{a.arm}_{net}_T{T}_r{grank}.pt")
            rec["ok"] = ok
            bad += [] if ok else [f"T={T} round {rnd}"]
            del rec["digests"]
            emit("RESULT", rec)
    if a.shared and not a.no_uneven and (two or op._nodes):
        res = (shared2_cases if two else shared_cases)(op, net, W, a.seed, grank, dev)
        allr = gather([float(v) for v in res.values()])
        res = {k: int(sum(r[i] for r in allr)) for i, k in enumerate(res)}
        ok = all(v == WORLD for v in res.values())
        bad += [] if ok else [f"shared cases {res}"]
        emit("CASE", dict(arm=a.arm, net=net, case="shared", **res, ok=ok))
    if not a.no_uneven and not a.no_ref:
        for n in sorted({min(op.d_rows, m_max), 1024, 4096} & set(range(1, m_max + 1))):
            Ts = uneven_ts(n)
            T = Ts[grank]
            x, wts, ids = make_inputs(net, T, grank, a.seed, dev)
            out = torch.full((T, H), float("nan"), dtype=torch.bfloat16, device=dev)
            if two:  # rows past T of the caller's buffer stay as they were
                sx = shared2_x(net, T, grank, a.seed, dev)
                so = torch.full(
                    (n + 8, sx.shape[1]), float("nan"), dtype=torch.bfloat16, device=dev
                )
                got, gs = op(
                    x, wts, ids, out=out, max_tokens=n, shared_x=sx, shared_out=so[:T]
                )
                again, s2 = _clone(op(x, wts, ids, max_tokens=n, shared_x=sx))
                torch.cuda.synchronize()
                err = shared2_err(net, sx, s2, D1, D2)  # collective
                sh_ok = C.bits_eq(so[:T], s2) and bool(so[T:].isnan().all())
                sh_ok = sh_ok and err <= SH_TOL["bf16"]
            else:
                got = op(x, wts, ids, out=out, max_tokens=n)
                again = op(x, wts, ids, max_tokens=n).clone()
                torch.cuda.synchronize()
                sh_ok = True
            same = got.data_ptr() == out.data_ptr() and C.bits_eq(out, again) and sh_ok
            ref = reference(net, Ts, grank, W1, W2, a.seed, dev)
            if a.shared and not two and T:
                ref = ref + shared_ref(net, a.shared, x[ref_rows(T).to(dev)], D1, D2)
            l2, row = rel_l2(out, ref, T)
            allok = gather([float(same)])
            ok = l2 <= L2_TOL and all(r[0] for r in allok)
            bad += [] if ok else [f"uneven n={n}"]
            emit(
                "CASE",
                dict(
                    arm=a.arm,
                    net=net,
                    case="uneven",
                    n=n,
                    regime=op.regime_of(n),
                    Ts=list(Ts),
                    relL2=round(l2, 5),
                    out_eq=int(sum(r[0] for r in allok)),
                    ok=ok,
                ),
            )
        for n in (
            [v for v in (32, 200) if v <= min(op.d_rows, m_max)] if not a.shared else ()
        ):
            # every token on one expert: past the rows from which a rank could return fp8 rows
            x, wts, ids = make_inputs(net, n, grank, a.seed, dev, hot=5)
            y = op(x, wts, ids, max_tokens=n).clone()
            l2, _ = rel_l2(
                y, reference(net, [n] * WORLD, grank, W1, W2, a.seed, dev, 5), n
            )
            bad += [] if l2 <= HOT_TOL else [f"hot expert n={n}"]
            emit(
                "CASE",
                dict(
                    arm=a.arm,
                    net=net,
                    case="hot",
                    n=n,
                    relL2=round(l2, 5),
                    ok=l2 <= HOT_TOL,
                ),
            )
        late, count = check_late(
            op,
            net,
            [v for v in (1, 16, 200, 600) if v <= op.d_rows],
            grank,
            a.seed,
            dev,
        )
        allr = gather([float(late), float(count)])
        ok = all(r[0] for r in allr) and sum(r[1] for r in allr) > 0
        bad += [] if ok else ["words ahead of their rows"]
        emit(
            "CASE",
            dict(
                arm=a.arm,
                net=net,
                case="late",
                counted=int(sum(r[1] for r in allr)),
                ok=ok,
            ),
        )
        for n in (2048, 5000, 8192):
            if n <= m_max:
                lost = wire_check(op, net, n, grank, W, a.seed, dev)
                ranks = int(sum(r[0] for r in gather([float(bool(lost))])))
                bad += [f"wire n={n}"] if ranks else []
                emit(
                    "CASE",
                    dict(
                        case="wire", net=net, n=n, ok=not ranks, ranks=ranks, lost=lost
                    ),
                )
        ns = [n for n in (16, 48, 64, 200, 1500, 3000) if n <= m_max]
        many = [check_graphs(op, net, ns, grank, a.seed, dev)]
        many.append(
            check_plans(
                op, net, [n for n in ns if op.regime_of(n) == "P"], grank, a.seed, dev
            )
        )
        allok = [int(sum(v)) for v in zip(*gather([float(v) for v in many]))]
        bad += [] if allok == [WORLD] * 2 else [f"graphs / plans {allok}"]
        emit(
            "CASE",
            dict(
                arm=a.arm, net=net, case="graphs", n=ns, graphs=allok[0], plans=allok[1]
            ),
        )
        refuse = [
            (
                "max_tokens > m_max",
                lambda: op(x, wts, ids, max_tokens=m_max + 1),
                ValueError,
            ),
            (
                "T > max_tokens",
                lambda: op(*make_inputs(net, 2, grank, a.seed, dev), max_tokens=1),
                ValueError,
            ),
        ]
        if two:
            x2 = make_inputs(net, 2, grank, a.seed, dev)
            sx = shared2_x(net, 2, grank, a.seed, dev)
            fp8 = W._replace(shared=make_shared("m3", "fp8", a.seed, dev)[0])
            refuse += [
                ("no shared_x", lambda: op(*x2, max_tokens=2), ValueError),
                (
                    "shared_x rows",
                    lambda: op(*x2, max_tokens=2, shared_x=sx[:1]),
                    ValueError,
                ),
                (
                    "shared fp8",
                    lambda: op(*x2, max_tokens=2, shared_x=sx, expert_weights=fp8),
                    ValueError,
                ),
            ]
        for what, fn, exc in refuse:
            try:
                fn()
                bad.append(f"refusal {what}: nothing raised")
            except exc:
                pass
    torch.cuda.synchronize()
    dist.barrier()
    op.close()
    rail_comm.destroy()
    node_comm.destroy()
    dist.barrier()
    dist.destroy_process_group()
    if grank == 0:
        print(
            f"CHECK {net} {'PASS' if not bad else 'FAIL ' + '; '.join(bad[:8])}",
            flush=True,
        )
    return 1 if bad else 0


def test_internode_host():
    assert check_host() == []


def test_shared_bf16_tiles():
    """k3's shared expert alone on one GPU: every tile of its tables, its workgroups in parts, rows past T untouched."""
    import pytest

    if (
        not torch.cuda.is_available()
        or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
    ):
        pytest.skip("gfx950")
    from mori.ops.mega_moe.internode import shared_bf16 as S
    from mori.ops.mega_moe.internode.op import SHARED2

    dev = torch.device("cuda", torch.cuda.current_device())
    sw, d1, d2 = make_shared2("k3", 1, dev)
    sh = S.SharedBf16(
        hidden=SHARED2["k3"][0], inter=SHARED2["k3"][1], m_max=2304, device=dev
    )
    for n in (1, 13, 32, 60, 128, 250, 384, 1024, 1600, 2100):
        for t in {n, n // 2, 1}:
            x = shared2_x("k3", t, 0, n, dev)
            out = torch.full(
                (t + 8, x.shape[1]), float("nan"), dtype=torch.bfloat16, device=dev
            )
            r = sh.rows(x, out[:t], sw, n)
            for upto in (5, 16, 25, 32):
                r.run(upto)
            torch.cuda.synchronize()
            tol = SH_TOL["bf16"] * (1 if t >= 16 else 3)
            assert shared2_err("k3", x, out[:t], d1, d2) <= tol, (n, t)
            assert bool(out[t:].isnan().all()), (n, t)


def test_internode():
    import pytest

    if int(os.environ.get("WORLD_SIZE", 1)) != WORLD:
        pytest.skip("2 nodes x 8 ranks under torchrun")
    assert main([]) == 0


if __name__ == "__main__":
    raise SystemExit(main())
