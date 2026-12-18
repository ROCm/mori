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
"""Ranks for ``test_sglang_minimax_h3.py``: the plugin's fused path on 8 GPUs,
without SGLang.

Stand-ins take SGLang's place: the attention module, with H3's shapes (hidden 5376,
56 heads of 128); the q/k RMSNorm + RoPE function; and a dense varlen attention
backend on torch's SDPA. The reference is SGLang's Ulysses path over the same
pieces, in torch: qkv GEMM, norm + RoPE on this rank's rows, all-to-all, attention,
all-to-all, out_proj GEMM. Every call goes through the plugin's dispatch, as the
hook on ``MiniMaxH3Attention.forward`` does, with the reference as SGLang's forward.

Prints one ``RESULT_JSON`` line from rank 0 with every rank's verdict.
"""

from __future__ import annotations

import json
import os
import sys
import types
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from mori.integrations.sglang import minimax_h3 as h3

HIDDEN, HEADS, HD = 5376, 56, 128
INNER = HEADS * HD
#: Rows per rank: whole 128-row granules, 384 a partial last 256-row GEMM tile.
M_PLAN = (256, 384)
#: Both paths run the same norm, RoPE and attention; only the GEMMs differ (FlyDSL
#: against torch's), at bf16 rounding: about 5e-5. Even one wrong row of M moves the
#: output by about sqrt(2/M), 0.07-0.09 here.
TOL = 1e-3
#: The control, the reference with each rank's RoPE rows reversed, must land at
#: least this far away. Reversing changes relative positions, which are all RoPE
#: sees; it lands near 0.8-0.9.
CONTROL_MIN = 5e-2


class _Attention:
    """A dense varlen attention backend on torch's SDPA, one segment at a time."""

    softmax_scale = HD**-0.5
    causal = False

    def forward_varlen(self, q, k, v, *, cu_seqlens, max_seqlen, cu_seqlens_host=None):
        bounds = cu_seqlens_host or tuple(cu_seqlens.tolist())
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        for a, b in zip(bounds[:-1], bounds[1:]):
            o = F.scaled_dot_product_attention(
                q[a:b].transpose(0, 1),
                k[a:b].transpose(0, 1),
                v[a:b].transpose(0, 1),
                scale=self.softmax_scale,
            )
            out[a:b] = o.transpose(0, 1)
        return out


def _apply_qk_norm_rope(q, k, q_norm, k_norm, head_dim, cos_sin_cache, positions):
    """Stands in for SGLang's: RMSNorm over each head, then NeoX RoPE from the
    ``cos | sin`` halves of the cache rows at ``positions``."""
    cos, sin = cos_sin_cache.index_select(0, positions).float().chunk(2, dim=-1)
    cos = torch.cat((cos, cos), dim=-1)[:, None]
    sin = torch.cat((sin, sin), dim=-1)[:, None]

    def one(x, norm):
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.eps) * norm.weight
        x1, x2 = x.chunk(2, dim=-1)
        return (x * cos + torch.cat((-x2, x1), dim=-1) * sin).to(torch.bfloat16)

    return one(q, q_norm), one(k, k_norm)


def _stand_in_module():
    mod = types.ModuleType("h3_stand_in")
    mod._apply_qk_norm_rope = _apply_qk_norm_rope
    mod._minimax_h3_bind_attention_backend = lambda attn, dtype: None
    mod.is_in_breakable_cuda_graph = lambda: False
    return mod


def _attention_module():
    """The same weights on every rank."""
    g = torch.Generator(device="cuda").manual_seed(1234)

    def lin(n, k):
        w = torch.randn(n, k, generator=g, device="cuda") / k**0.5
        return SimpleNamespace(weight=w.to(torch.bfloat16), bias=None)

    def norm():
        w = 1 + 0.1 * torch.randn(HD, generator=g, device="cuda")
        return SimpleNamespace(weight=w, eps=1e-6)

    return SimpleNamespace(
        qkv_proj=lin(3 * INNER, HIDDEN),
        out_proj=lin(HIDDEN, INNER),
        num_heads=HEADS,
        head_dim=HD,
        q_norm=norm(),
        k_norm=norm(),
        hybrid=None,
        tp_size=1,
        bcg_breakpoint=False,
        prefix="blocks.0.attn",
        _attention_backend_enum=SimpleNamespace(name="TORCH_SDPA"),
        _attention_impl=_Attention(),
    )


def _inputs(m, ws, rank):
    """This rank's rows and a request's forward arguments, as H3 passes them: the
    RoPE rows of this rank's tokens with local positions, and packed segments over
    the whole sequence, the last one padding."""
    s = ws * m
    g = torch.Generator(device="cuda").manual_seed(77 + 1000 * m + rank)
    x = torch.randn(m, HIDDEN, generator=g, device="cuda").to(torch.bfloat16)
    inv_freq = 10000.0 ** (-torch.arange(0, HD // 2, device="cuda") / (HD // 2))
    theta = torch.arange(s, device="cuda")[:, None].float() * inv_freq[None]
    table = torch.cat((theta.cos(), theta.sin()), dim=-1).to(torch.bfloat16)
    cos_sin = table[rank * m : (rank + 1) * m].clone()
    positions = torch.arange(m, device="cuda")
    bounds = (0, s // 3, s - 40, s)
    return x, dict(
        rope_cache=(cos_sin, positions),
        cu_seqlens=torch.tensor(bounds, device="cuda", dtype=torch.int32),
        cu_seqlens_host=bounds,
        max_seqlen=max(b - a for a, b in zip(bounds[:-1], bounds[1:])),
        ulysses_active=True,
        ring_active=False,
    )


def reference(attn, x, *, rope_cache, cu_seqlens, max_seqlen, **kwargs):
    """SGLang's Ulysses attention over the stand-ins: x [M, hidden] -> [M, hidden]."""
    ws = dist.get_world_size()
    m, hd = x.shape[0], attn.head_dim
    h = attn.num_heads // ws
    q, k, v = (
        t.reshape(m, attn.num_heads, hd)
        for t in (x @ attn.qkv_proj.weight.t()).split(INNER, dim=-1)
    )
    cos_sin, positions = rope_cache
    q, k = _apply_qk_norm_rope(q, k, attn.q_norm, attn.k_norm, hd, cos_sin, positions)

    def to_heads(t):  # this rank's rows, all heads -> every row, this rank's heads
        send = t.reshape(m, ws, h, hd).transpose(0, 1).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        return recv.reshape(ws * m, h, hd)

    o = attn._attention_impl.forward_varlen(
        to_heads(q),
        to_heads(k),
        to_heads(v),
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        cu_seqlens_host=kwargs.get("cu_seqlens_host"),
    )
    send = o.reshape(ws, m, h, hd).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)  # [source, this rank's rows, its heads]
    o = recv.permute(1, 0, 2, 3).reshape(m, INNER)
    return o @ attn.out_proj.weight.t()


def _rel(a, b) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def main() -> int:
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    cpu = dist.new_group(backend="gloo")
    rank, ws = dist.get_rank(), dist.get_world_size()
    os.environ["MORI_H3_FUSED"] = "1"
    # The stand-ins are not SGLang's code, whose sources the plugin checks.
    os.environ["MORI_H3_ALLOW_UNVALIDATED"] = "1"
    attn, mod = _attention_module(), _stand_in_module()
    h3._STATE = h3._State(
        n_qkv=3 * INNER,
        hidden=HIDDEN,
        inner=INNER,
        m_max=max(M_PLAN),
        ws=ws,
        rank=rank,
        group=dist.group.WORLD,
        cpu_group=cpu,
    )
    checks, ok = [], True
    with torch.no_grad():
        for m in M_PLAN:
            x, kw = _inputs(m, ws, rank)
            ref = reference(attn, x, **kw)
            out = h3._dispatch(mod, reference, attn, x, **kw).clone()
            again = h3._dispatch(mod, reference, attn, x, **kw).clone()
            kept = h3._dispatch(mod, reference, attn, x, **{**kw, "ring_active": True})
            cos_sin, positions = kw["rope_cache"]
            flipped = reference(
                attn, x, **{**kw, "rope_cache": (cos_sin.flip(0), positions)}
            )
            torch.cuda.synchronize()
            c = {
                "m": m,
                "rel": _rel(out, ref),
                "same_bytes_again": torch.equal(out, again),
                "sglang_path_untouched": torch.equal(kept, ref),
                "control_rel": _rel(out, flipped),
            }
            c["ok"] = (
                c["rel"] < TOL
                and c["same_bytes_again"]
                and c["sglang_path_untouched"]
                and c["control_rel"] > CONTROL_MIN
            )
            ok &= c["ok"]
            checks.append(c)
    counts = h3.counts()
    want = {
        "fused": 2 * len(M_PLAN),
        "fallback": len(M_PLAN),
        "fallback_reasons": {"not ulysses-only": len(M_PLAN)},
        "fused_m": {str(m): 2 for m in M_PLAN},
    }
    counts_ok = all(counts[k] == v for k, v in want.items())
    res = {"ok": ok and counts_ok, "checks": checks, "counts": counts}
    st = h3._STATE
    st.qkv.close()
    st.oproj.close()
    st.comm.destroy()
    gathered = [None] * ws
    dist.all_gather_object(gathered, res, group=cpu)
    if rank == 0:
        print("RESULT_JSON " + json.dumps({"case": "fused_path", "ranks": gathered}))
    dist.barrier(group=cpu)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
