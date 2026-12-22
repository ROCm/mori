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
``forward(max_tokens=<EP-wide max rows>, mask_invalid_slots=True)``). On a layout aiter's fused kernels serve
natively (DeepSeek V4 Pro EP8, V4.1 Flash EP8 / EP4 / EP2, MiniMax M3 EP4; ``fused_layout_supported``) that is its
small-input kernel at capacities (256, 512) up to 512 rows a rank, and its large-input kernel above (m_max in
LARGE_M_MTPRS), each with aiter's own per-layout tune. For MiniMax M3 at EP8 the layout is not one of aiter's
FUSED_LAYOUTS, so every call takes the staged route (compact dispatch + Stage1 + Stage2 launches).
AITER_ARM_CAPS="a,b,..." (process env) pins the small-input capacities of every native instance.

Forced routes (``route=`` or env AITER_ARM_ROUTE):
  "staged"      routed=False: the staged route only.
  "small"       native layout: the small-input kernel at the one capacity m_max (<= 512) with aiter's own tune.
                Other layouts: the small-input fused kernel (mega_moe_small_m.py, aiter's MiniMax EP4 route) at this
                layout: our module adds the layout to aiter's FUSED_LAYOUTS as a small-input-only layout (like
                M31_EP4_LAYOUT) while the instance is built; untuned base config. Capacities: m_max if m_max <= 512,
                else (256, 512) and the staged route above 512 rows.
  "small_m31"   as "small" with aiter's MiniMax EP4 tune (_tune_m31_ep4_small: BF16 combine rows, its bucket
                knobs); the forced route for MiniMax M3 (aiter's MiniMax numerics; "small" mixes FP8 rows under skew).
  "small_draft" as "small" with the EP8 16-experts-a-rank tune of the V4.1-Flash draft MoE (BF16 rows).
  "small_v41e8" / "small_v4pro": aiter's EP8 V4.1-Flash tune + the per-bucket knobs of EP8 V4.1-Flash / V4-Pro.
  "fused_silu" / "large_silu": SiLU only (bench --act silu), the large-input kernel as a timing reference.
  "large"       the large-input fused kernel: refused for swigluoai (its epilogue is SiLU only; aiter keeps MiniMax M3
                small-input-only for that reason).
Shared expert (``shared_layer``): forward(shared_in=) with a V4.1-Flash-shaped FP8 shared expert (E4M3 weights in
the (16, 16) preshuffle, 32x32-block E8M0 scales, aiter's op test recipe); AITER_MEGA_SHARED_IN=1 (the shared
expert inside aiter's kernels where it takes it: V4.1-Flash layouts only) or 0 (routed + its dense launches).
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
    # modules holding their own copy (older aiter; 0832c584ee reads it in mega_moe_config only)
    copies = {
        m: m.SMALL_M_ONLY_LAYOUTS for m in (V, L) if hasattr(m, "SMALL_M_ONLY_LAYOUTS")
    }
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
        for m in copies:
            m.SMALL_M_ONLY_LAYOUTS = C.SMALL_M_ONLY_LAYOUTS
        C._FUSED_SWIGLU_LIMITS = {**C._FUSED_SWIGLU_LIMITS, fused: float(limit)}
        C._FUSED_ACTS = {**C._FUSED_ACTS, fused: act}
        if tune != "base":
            C._fused_config = tuned
        yield
    finally:
        for k, v in saved.items():
            setattr(C, k, v)
        for m, v in copies.items():
            m.SMALL_M_ONLY_LAYOUTS = v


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
        mt = self._max_tokens(rows)
        if os.environ.get("AITER_ARM_LOG_ROUTE") == "1":
            # rank 0: the (route, capacity) of each new (rows, max_tokens)
            seen = self.__dict__.setdefault("_seen", set())
            if dist.get_rank() == 0 and (rows, mt) not in seen:
                seen.add((rows, mt))
                print(
                    f"[aiter_arm] ROUTE {self.route}@{self.m_max} T={rows} max_tokens={mt} "
                    f"-> {self.moe._route(rows, mt)}",
                    flush=True,
                )
        return self.moe.forward(
            x.contiguous(),
            topk_weights.float().contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            max_tokens=mt,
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
    act, limit = net.get("act", "silu"), float(net.get("swiglu_limit") or 0.0)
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
        **(
            dict(zip(("situ_beta", "situ_linear_beta"), net["situ_betas"]))
            if act == "situv2"
            else {}
        ),
    )
    from aiter.jit.utils.chip_info import get_gfx_runtime

    native = C.fused_layout_supported(
        arch=get_gfx_runtime(),
        world_size=world,
        model_dim=hidden,
        inter_dim=inter,
        experts=experts,
        topk=topk,
        quant=quant,
        swiglu_limit=limit,
        act=act,
    )
    caps_env = tuple(
        int(c) for c in os.environ.get("AITER_ARM_CAPS", "").split(",") if c.strip()
    )
    if route == "auto":
        pin = dict(small_m_mtprs=caps_env) if native and caps_env else {}
        moe = MegaMoEV2(routed=True, **pin, **kw)
    elif route == "small" and native:
        # aiter's own small-input route and tune at the one capacity m_max (no large-input kernel at <= 512)
        top = C.small_m_max_mtpr(world, experts // world, hidden, inter)
        if int(m_max) > top:
            raise ValueError(f"route small (native): m_max {m_max} > {top}; use auto")
        moe = MegaMoEV2(routed=True, small_m_mtprs=caps_env or (int(m_max),), **kw)
        if not moe._small_m_runtimes:
            raise RuntimeError("route small: aiter built no small-input runtime")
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
    layer.cfg = dict(hidden=hidden, inter=inter, limit=limit, native=native)
    if rank == 0:
        print(
            f"[aiter_arm] route={route} m_max={m_max} wire={combine_wire} small_m={plan.small_m_mtprs} "
            f"large_m={plan.large_m} small_m_max_tokens={plan.small_m_max_tokens} "
            f"fixed_slot={plan.fixed_slot_dispatch} routes={routes} native={native} quant={quant} "
            f"act={act} limit={limit}",
            flush=True,
        )
    torch.cuda.synchronize()
    return layer


# --- shared expert (forward(shared_in=)) ----------------------------------------------------------


class SharedIn:
    """A V4.1-Flash-shaped FP8 shared expert as aiter's op test builds it (op_tests/multigpu_tests/
    test_mega_moe_v2.py ``_shared_in_expert``): E4M3 ``[gate | up]`` / down weights in the (16, 16) preshuffle with
    32x32-block E8M0 scales; ``self(x)`` -> a ``SharedExpertInput`` whose dense run is gemm_a8w8_blockscale ->
    clamped silu_and_mul -> group-32 MXFP8 quant -> gemm_a8w8_blockscale. ``copies``: one weight set a chain layer
    (``select_layer``).

    ``pre``: x's MXFP8 pair comes from ``prep(x)`` (static buffers, filled outside the timed region), as ATOM's
    FFN seam hands it over (hc_ffn_fuse_quant); else it is quantized in the call. ``act`` "fused": the dense run's
    activation is aiter's silu_and_mul_mxfp8 (ATOM's Expert), "split": silu_and_mul then per_1x32_mx_quant.
    """

    def __init__(self, device, hidden, inter, limit, seed=5, copies=1):
        from aiter import dtypes
        from aiter.ops.shuffle import shuffle_weight

        self.dev, self.hidden, self.inter, self.limit = device, hidden, inter, limit
        gen = torch.Generator(device=device).manual_seed(seed)
        e8 = dtypes.fp8_e8m0

        def weight(rows, cols):
            w = (torch.randn((rows, cols), device=device, generator=gen) * 0.5).to(
                torch.float8_e4m3fn
            )
            scale = torch.randint(
                117,
                122,
                (rows // 32, cols // 32),
                device=device,
                generator=gen,
                dtype=torch.uint8,
            )
            self.raw.append((w, scale))
            return shuffle_weight(w, (16, 16)).contiguous(), scale.view(e8)

        self.raw = (
            []
        )  # (E4M3 [rows, cols] unshuffled, uint8 block scales) of gate_up and down
        base = (*weight(2 * inter, hidden), *weight(hidden, inter))
        self.sets = [base] + [
            tuple(t.clone() for t in base) for _ in range(max(1, copies) - 1)
        ]
        self.layer = 0
        self.pairs = {}

    def select_layer(self, layer):
        self.layer = layer % len(self.sets)

    def prep(self, x):
        """x's MXFP8 pair into this row count's static buffers (the seam's output)."""
        from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant

        rows = int(x.shape[0])
        if rows not in self.pairs:
            self.pairs[rows] = (
                torch.empty(
                    (rows, self.hidden), dtype=torch.float8_e4m3fn, device=x.device
                ),
                torch.empty(
                    (rows, self.hidden // 32), dtype=torch.uint8, device=x.device
                ),
            )
        q, s = self.pairs[rows]
        if rows:
            per_1x32_mx_quant(x, quant_mode="fp8", out=(q, s))
        return q, s

    def __call__(self, x, pre=False, act="split"):
        from aiter import dtypes, silu_and_mul
        from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant
        from aiter.ops.flydsl.kernels.mega_moe.weights import SharedExpertInput
        from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale

        e8 = dtypes.fp8_e8m0
        gate_up, gate_up_scale, down, down_scale = self.sets[self.layer]
        rows = int(x.shape[0])
        if pre:
            if rows not in self.pairs or not torch.cuda.is_current_stream_capturing():
                self.prep(x)
            x_fp8, x_scale = self.pairs[rows]
        elif rows:
            x_fp8, x_scale = per_1x32_mx_quant(x, quant_mode="fp8")
        else:
            x_fp8 = torch.empty(
                (0, self.hidden), dtype=torch.float8_e4m3fn, device=x.device
            )
            x_scale = torch.empty(
                (0, self.hidden // 32), dtype=torch.uint8, device=x.device
            )

        def dense():
            gu = gemm_a8w8_blockscale(
                x_fp8,
                gate_up,
                x_scale.view(e8),
                gate_up_scale,
                dtype=dtypes.bf16,
                isBpreshuffled=True,
            )
            if act == "fused":
                import aiter

                mid_fp8 = torch.empty(
                    (rows, self.inter), dtype=torch.float8_e4m3fn, device=x.device
                )
                mid_scale = torch.empty(
                    (rows, self.inter // 32), dtype=torch.uint8, device=x.device
                )
                aiter.silu_and_mul_mxfp8(mid_fp8, gu, mid_scale, self.limit)
            else:
                mid = torch.empty(
                    (rows, self.inter), dtype=dtypes.bf16, device=x.device
                )
                silu_and_mul(mid, gu, self.limit)
                mid_fp8, mid_scale = per_1x32_mx_quant(mid, quant_mode="fp8")
            return gemm_a8w8_blockscale(
                mid_fp8,
                down,
                mid_scale.view(e8),
                down_scale,
                dtype=dtypes.bf16,
                isBpreshuffled=True,
            )

        return SharedExpertInput(
            x_fp8=x_fp8,
            x_scale=x_scale.view(e8),
            gate_up=gate_up,
            gate_up_scale=gate_up_scale,
            down=down,
            down_scale=down_scale,
            dense=dense,
        )


class ProShared:
    """DeepSeek V4 Pro's dense shared expert as ATOM's Expert.forward runs it: 128x128-block E8M0 FP8 weights in
    the (16, 16) preshuffle; per_1x128 E8M0 quant (column-major scales) -> gemm_a8w8_blockscale_bpreshuffle ->
    silu_and_mul(limit) -> per_1x128 quant -> gemm_a8w8_blockscale_bpreshuffle (BF16 out).
    """

    def __init__(self, device, hidden, inter, limit, seed=5, copies=1):
        from aiter import dtypes
        from aiter.ops.shuffle import shuffle_weight

        self.hidden, self.inter, self.limit = hidden, inter, limit
        gen = torch.Generator(device=device).manual_seed(seed)
        e8 = dtypes.fp8_e8m0

        def weight(rows, cols):
            w = (torch.randn((rows, cols), device=device, generator=gen) * 0.5).to(
                torch.float8_e4m3fn
            )
            scale = torch.randint(
                117,
                122,
                (rows // 128, cols // 128),
                device=device,
                generator=gen,
                dtype=torch.uint8,
            )
            self.raw.append((w, scale))
            return shuffle_weight(w, (16, 16)).contiguous(), scale.view(e8)

        self.raw = (
            []
        )  # (E4M3 [rows, cols] unshuffled, uint8 block scales) of gate_up and down
        base = (*weight(2 * inter, hidden), *weight(hidden, inter))
        self.sets = [base] + [
            tuple(t.clone() for t in base) for _ in range(max(1, copies) - 1)
        ]
        self.layer = 0

    def select_layer(self, layer):
        self.layer = layer % len(self.sets)

    def __call__(self, x):
        from aiter import dtypes, silu_and_mul
        from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle
        from aiter.ops.quant import per_group_quant_hip

        gate_up, gate_up_scale, down, down_scale = self.sets[self.layer]
        rows = int(x.shape[0])

        def quant(t):
            return per_group_quant_hip(
                t,
                quant_dtype=dtypes.fp8,
                group_size=128,
                transpose_scale=True,
                scale_type=dtypes.fp8_e8m0,
            )

        xq, xs = quant(x)
        gu = gemm_a8w8_blockscale_bpreshuffle(
            xq, gate_up, xs, gate_up_scale, dtypes.bf16
        )
        mid = torch.empty((rows, self.inter), dtype=dtypes.bf16, device=x.device)
        silu_and_mul(mid, gu, self.limit)
        aq, as_ = quant(mid)
        return gemm_a8w8_blockscale_bpreshuffle(aq, down, as_, down_scale, dtypes.bf16)


@contextlib.contextmanager
def _shared_in_env(value):
    old = os.environ.get("AITER_MEGA_SHARED_IN")
    os.environ["AITER_MEGA_SHARED_IN"] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("AITER_MEGA_SHARED_IN", None)
        else:
            os.environ["AITER_MEGA_SHARED_IN"] = old


# mode -> (arm suffix, forward(shared_in=), AITER_MEGA_SHARED_IN, x pair from prep, dense act)
SHARED_MODES = {
    "fused": ("+shin", True, "1", False, "split"),
    "fusedP": ("+shinP", True, "1", True, "split"),
    "dense": ("+shd", True, "0", False, "split"),
    "denseA": ("+shdA", False, None, True, "fused"),
    "pro": ("+shpro", False, None, False, None),
    "proalt": ("+shproalt", False, None, False, None),
}
_ALT = {}


def _alt_stream(device):
    if device not in _ALT:
        _ALT[device] = torch.cuda.Stream(device=device)
    return _ALT[device]


class AiterSharedLayer:
    """``base``'s instance with a shared expert, by ``mode`` (SHARED_MODES):
    fused / fusedP: forward(shared_in=), AITER_MEGA_SHARED_IN=1 (aiter computes the shared expert in its kernels
    where a call takes it, else dense); fusedP takes x's pair from ``prep`` (ATOM's seam pair, untimed).
    dense: forward(shared_in=) with AITER_MEGA_SHARED_IN=0 (routed + its dense launches, added in place).
    denseA: ATOM's dense Expert: the shared expert first (seam pair, silu_and_mul_mxfp8), routed, ``routed + shared``.
    pro / proalt: V4 Pro's dense shared expert (ProShared) first then routed on one stream (ATOM's single stream),
    or on a side stream issued after the routed call (ATOM's dual stream: alt waits for the current stream, joins
    before the add), then ``routed + shared``.
    The first eager call of each T (fused modes) checks fused == routed + dense bit for bit on every rank.
    """

    def __init__(self, base, shared, mode, rank):
        self.base, self.shared, self.mode, self.rank = base, shared, mode, rank
        self.moe = base.moe
        self.route = base.route
        sfx, self.shin, self.env, self.pre, self.act = SHARED_MODES[mode]
        self.fused = self.env == "1"
        self.name = base.route + sfx
        self.checked = set()
        self.paths = {}
        if self.pre:
            self.prep = shared.prep

    def select_layer(self, layer):
        self.shared.select_layer(layer)

    def _fwd(self, x, w, ids, mt, s, env):
        with _shared_in_env(env):
            return self.moe.forward(
                x, w, ids, max_tokens=mt, mask_invalid_slots=True, shared_in=s
            )

    def _shared(self, x):
        return self.shared(x, pre=self.pre, act=self.act)

    def __call__(self, x, topk_weights, topk_ids):
        rows = int(x.shape[0])
        x = x.contiguous()
        w = topk_weights.float().contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        mt = self.base._max_tokens(rows)
        if not self.shin:
            return self._serial_or_alt(x, w, ids, mt, rows)
        capturing = torch.cuda.is_current_stream_capturing()
        if self.fused and not capturing and rows and rows not in self.checked:
            self.checked.add(rows)
            s1 = self._shared(x)
            got = self._fwd(x, w, ids, mt, s1, "1")[:rows].clone()
            routed = self.moe.forward(
                x, w, ids, max_tokens=mt, mask_invalid_slots=True
            )[:rows].clone()
            ref = routed + self._shared(x).dense()
            bad = int((got.view(torch.int16) != ref.view(torch.int16)).sum().item())
            t = torch.tensor([bad, int(not s1.used_dense), 1], dtype=torch.int64)
            dist.all_reduce(t)
            self.paths[rows] = (int(t[1]), int(t[2]))
            if self.rank == 0:
                print(
                    f"[aiter_arm] SHIN_CHECK {self.name} T={rows} max_tokens={mt} "
                    f"route={self.moe._route(rows, mt)[0]} in_kernel_ranks={int(t[1])}/{int(t[2])} "
                    f"bad_elements={int(t[0])} {'PASS' if int(t[0]) == 0 else 'FAIL'}",
                    flush=True,
                )
        s = self._shared(x)
        return self._fwd(x, w, ids, mt, s, self.env)

    def _shared_out(self, x):
        if self.mode in ("pro", "proalt"):
            return self.shared(x)
        return self._shared(x).dense()

    def _serial_or_alt(self, x, w, ids, mt, rows):
        if self.mode != "proalt" or not rows:
            sh = self._shared_out(x) if rows else None
            routed = self.moe.forward(x, w, ids, max_tokens=mt, mask_invalid_slots=True)
            return routed if sh is None else routed[:rows] + sh
        # ATOM's dual_stream_moe_forward: routed issued (captured) first, shared on alt_stream
        cur = torch.cuda.current_stream()
        alt = _alt_stream(x.device)
        alt.wait_stream(cur)
        routed = self.moe.forward(x, w, ids, max_tokens=mt, mask_invalid_slots=True)
        with torch.cuda.stream(alt):
            sh = self._shared_out(x)
        cur.wait_stream(alt)
        if not torch.cuda.is_current_stream_capturing():
            sh.record_stream(cur)
        return routed[:rows] + sh


def shared_layer(
    layer, rank, mode, copies=1, seed=5, pro_dims=(7168, 3072), shared=None
):
    """An arm of ``layer``'s instance with a shared expert (``mode``: SHARED_MODES); one SharedIn (Flash-shaped,
    the layer's dims) / ProShared (``pro_dims``) per base layer, or ``shared`` (one of them, the caller's) when its
    kind is the mode's."""
    cfg = layer.cfg
    pro = mode in ("pro", "proalt")
    if shared is not None and isinstance(shared, ProShared) == pro:
        return AiterSharedLayer(layer, shared, mode, rank)
    if pro:
        if not hasattr(layer, "_pro_shared"):
            layer._pro_shared = ProShared(
                layer.moe.dev, *pro_dims, cfg["limit"], seed, copies
            )
        return AiterSharedLayer(layer, layer._pro_shared, mode, rank)
    if not hasattr(layer, "_shared_in"):
        layer._shared_in = SharedIn(
            layer.moe.dev, cfg["hidden"], cfg["inter"], cfg["limit"], seed, copies
        )
    return AiterSharedLayer(layer, layer._shared_in, mode, rank)
