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
"""aiter MegaMoEV2 (aiter main) as a bench arm: ``make_aiter_layer(...) -> f(x, topk_weights, topk_ids)``.

Default route ("auto"): what MegaMoEV2 builds and picks itself, the way ATOM builds it (``routed=True``,
``forward(max_tokens=<EP-wide max rows>, mask_invalid_slots=True)``). For MiniMax M3 at EP8 the layout
(8 ranks, 128 experts, top-4, 6144 x 3072) is not one of aiter's FUSED_LAYOUTS, so every call takes the
staged route (compact dispatch + Stage1 + Stage2 launches).

Forced routes (``route=`` or env AITER_ARM_ROUTE):
  "staged"      routed=False: the staged route only.
  "small"       the small-input fused kernel (mega_moe_small_m.py, aiter's M3.1 EP4 route) at this layout: our
                module adds the layout to aiter's FUSED_LAYOUTS as a small-input-only layout (like M31_EP4_LAYOUT)
                while the instance is built; untuned base config. Capacities: m_max if m_max <= 512, else
                (256, 512) and the staged route above 512 rows.
  "small_m31"   as "small" with the M3.1 EP4 tune (_tune_m31_ep4_small: BF16 combine rows, its bucket knobs);
                the forced route to quote for M3 (aiter's M3.1 numerics; "small" mixes FP8 rows under skew).
  "small_draft" as "small" with the EP8 16-experts-a-rank tune of the V4.1-Flash draft MoE (BF16 rows).
  "small_v41e8" / "small_v4pro": aiter's EP8 V4.1-Flash tune + the per-bucket knobs of EP8 V4.1-Flash / V4-Pro.
  "fused_silu" / "large_silu": SiLU only (bench --act silu), the large-input kernel as a timing reference.
  "large"       the large-input fused kernel: refused for swigluoai (its epilogue is SiLU only; aiter keeps M3.1
                small-input-only for that reason).
aiter itself is never edited: the tables are monkeypatched from here and restored after construction.
"""

from __future__ import annotations

import contextlib
import os

import torch
import torch.distributed as dist

NAME = "auto"
# forced small-input routes -> the config tune applied at this layout
_SMALL_TUNES = {
    "small": "base",
    "small_m31": "m31",
    "small_draft": "draft",
    "small_v41e8": "v41e8",
    "small_v4pro": "v4pro",
}
_SHMEM_READY = False


def _ensure_shmem():
    """mori shmem for aiter's dispatch op (symmetric heap), once per process, on the bench's WORLD group."""
    global _SHMEM_READY
    if _SHMEM_READY:
        return
    os.environ.setdefault(
        "MORI_SHMEM_HEAP_SIZE", os.environ.get("AITER_ARM_HEAP", "16G")
    )
    import mori.shmem as ms

    ms.shmem_torch_process_group_init(dist.group.WORLD.group_name)
    _SHMEM_READY = True


def _shuffle(w1, w1_scale, w2, w2_scale):
    """Raw MX fp4 (rows [gate | up]) -> aiter's a16w4 preshuffle (gate/up interleaved), as its tests build."""
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    epr = w1.shape[0]
    w1k = shuffle_weight_a16w4(w1.view(torch.uint8).contiguous(), 16, True).contiguous()
    w1s = shuffle_scale_a16w4(
        w1_scale.view(torch.uint8).reshape(-1, w1_scale.shape[-1]), epr, True
    ).contiguous()
    w2k = shuffle_weight_a16w4(
        w2.view(torch.uint8).contiguous(), 16, False
    ).contiguous()
    w2s = shuffle_scale_a16w4(
        w2_scale.view(torch.uint8).reshape(-1, w2_scale.shape[-1]), epr, False
    ).contiguous()
    return w1k, w1s, w2k, w2s


@contextlib.contextmanager
def _fused_layout(
    world, experts, topk, hidden, inter, limit, act, tune, small_only=True
):
    """Register (world, hidden, inter, experts, topk) as a fused layout of aiter (small-input-only unless
    ``small_only=False``) while an instance is built (restored afterwards)."""
    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_config as C
    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_large_m as L
    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_v2 as V

    fused = (world, hidden, inter, experts, topk)
    layout = (world, experts // world, hidden, inter)
    saved = dict(
        FUSED_LAYOUTS=C.FUSED_LAYOUTS,
        SMALL_M_ONLY_LAYOUTS=C.SMALL_M_ONLY_LAYOUTS,
        _FUSED_SWIGLU_LIMITS=C._FUSED_SWIGLU_LIMITS,
        _FUSED_ACTS=C._FUSED_ACTS,
        _fused_config=C._fused_config,
    )
    saved_v, saved_l = V.SMALL_M_ONLY_LAYOUTS, L.SMALL_M_ONLY_LAYOUTS
    base_cfg = C._fused_config

    def tuned(bucket, mtpr, world_size, experts_per_rank, model_dim, inter_dim, quant):
        cfg = base_cfg(
            bucket, mtpr, world_size, experts_per_rank, model_dim, inter_dim, quant
        )
        if (
            world_size,
            experts_per_rank,
            model_dim,
            inter_dim,
        ) != layout or mtpr > C.SMALL_M_MAX_MTPR:
            return cfg
        if tune == "m31":
            return C._tune_m31_ep4_small(cfg, bucket)
        if tune == "draft":
            return C._tune_v41_flash_ep8_draft_small(cfg, bucket)
        if tune == "v41e8":
            return C._with_bucket_knobs(
                C._tune_v41_flash_ep8_small(cfg, bucket),
                C._V41_FLASH_EP8_SMALL_KNOBS.get(bucket),
            )
        if tune == "v4pro":
            return C._with_bucket_knobs(
                C._tune_v41_flash_ep8_small(cfg, bucket),
                C._V4_PRO_EP8_SMALL_KNOBS.get(bucket),
            )
        return cfg

    try:
        C.FUSED_LAYOUTS = C.FUSED_LAYOUTS | {fused}
        if small_only:
            C.SMALL_M_ONLY_LAYOUTS = C.SMALL_M_ONLY_LAYOUTS | {layout}
        V.SMALL_M_ONLY_LAYOUTS = C.SMALL_M_ONLY_LAYOUTS
        L.SMALL_M_ONLY_LAYOUTS = C.SMALL_M_ONLY_LAYOUTS
        C._FUSED_SWIGLU_LIMITS = {**C._FUSED_SWIGLU_LIMITS, fused: float(limit)}
        C._FUSED_ACTS = {**C._FUSED_ACTS, fused: act}
        if tune != "base":
            C._fused_config = tuned
        yield
    finally:
        for k, v in saved.items():
            setattr(C, k, v)
        V.SMALL_M_ONLY_LAYOUTS, L.SMALL_M_ONLY_LAYOUTS = saved_v, saved_l


class AiterLayer:
    def __init__(self, moe, route, m_max, world, sync_max):
        self.moe, self.route, self.m_max, self.world = moe, route, m_max, world
        self.name = route
        # True: the instance has more than one route, so every call needs the EP-wide max row count (one gloo
        # all-reduce on the host; inside a graph capture it is baked in like ATOM's padded batch size).
        self._sync_max = sync_max

    def _max_tokens(self, rows):
        if not self._sync_max:
            return self.m_max
        t = torch.tensor([rows], dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return int(t.item())

    def __call__(self, x, topk_weights, topk_ids):
        rows = int(x.shape[0])
        return self.moe.forward(
            x.contiguous(),
            topk_weights.float().contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            max_tokens=self._max_tokens(rows),
            mask_invalid_slots=True,
        )


def make_aiter_layer(
    *,
    rank,
    world,
    net,
    m_max,
    w1,
    w1_scale,
    w2,
    w2_scale,
    device,
    route=None,
    combine_wire=None,
    quant="a8w4",
):
    route = route or os.environ.get("AITER_ARM_ROUTE", "auto")
    combine_wire = combine_wire or os.environ.get("AITER_ARM_WIRE", "auto")
    torch.cuda.set_device(device)
    _ensure_shmem()
    from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2
    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_config as C

    experts, topk, hidden, inter = (
        int(net["experts"]),
        int(net["topk"]),
        int(net["hidden"]),
        int(net["inter"]),
    )
    act, limit = net.get("act", "silu"), float(net.get("swiglu_limit", 0.0))
    if act == "swigluoai" and abs(float(net.get("swiglu_alpha", 1.702)) - 1.702) > 1e-6:
        raise ValueError("aiter's swigluoai has alpha 1.702 baked in")
    if route == "large" or (route in ("fused_silu", "large_silu") and act != "silu"):
        raise ValueError(
            "aiter's large-input kernel has a SiLU-only epilogue (no act=); not an M3 route"
        )
    w1k, w1s, w2k, w2s = _shuffle(w1, w1_scale, w2, w2_scale)
    kw = dict(
        rank=rank,
        world_size=world,
        model_dim=hidden,
        inter_dim=inter,
        experts=experts,
        topk=topk,
        quant=quant,
        w1=w1k,
        w1_scale=w1s,
        w2=w2k,
        w2_scale=w2s,
        max_tok_per_rank=int(m_max),
        swiglu_limit=limit,
        act=act,
        combine_wire=combine_wire,
        device=device.index,
    )
    if route == "auto":
        moe = MegaMoEV2(routed=True, **kw)
    elif route == "staged":
        moe = MegaMoEV2(routed=False, **kw)
    elif route in _SMALL_TUNES:
        tune = _SMALL_TUNES[route]
        caps = (int(m_max),) if m_max <= C.SMALL_M_MAX_MTPR else C.DEFAULT_SMALL_M_MTPRS
        with _fused_layout(world, experts, topk, hidden, inter, limit, act, tune):
            moe = MegaMoEV2(routed=True, small_m_mtprs=caps, **kw)
        if not moe._small_m_runtimes:
            raise RuntimeError(f"route {route}: aiter built no small-input runtime")
    elif route in ("fused_silu", "large_silu"):
        # SiLU only (bench --act silu): the large-input kernel at this layout, as a timing reference.
        # fused_silu: small-input up to 512 rows + large-input above (a full fused layout); large_silu: large only.
        if int(m_max) not in C.LARGE_M_MTPRS:
            raise ValueError(f"the large-input kernel needs m_max in {C.LARGE_M_MTPRS}")
        caps = C.DEFAULT_SMALL_M_MTPRS if route == "fused_silu" else ()
        with _fused_layout(
            world, experts, topk, hidden, inter, limit, act, "base", small_only=False
        ):
            moe = MegaMoEV2(routed=True, small_m_mtprs=caps, **kw)
        if moe._large_m is None:
            raise RuntimeError(f"route {route}: aiter built no large-input runtime")
    else:
        raise ValueError(f"unknown aiter route {route!r}")
    plan = moe._bundle_plan
    routes = (
        len(plan.small_m_mtprs)
        + (1 if plan.large_m else 0)
        + (0 if plan.small_m_mtprs and plan.small_m_mtprs[-1] >= m_max else 1)
    )
    layer = AiterLayer(moe, route, int(m_max), world, sync_max=routes > 1)
    if rank == 0:
        print(
            f"[aiter_arm] route={route} m_max={m_max} wire={combine_wire} small_m={plan.small_m_mtprs} "
            f"large_m={plan.large_m} fixed_slot={plan.fixed_slot_dispatch} routes={routes} "
            f"act={act} limit={limit}",
            flush=True,
        )
    torch.cuda.synchronize()
    return layer
