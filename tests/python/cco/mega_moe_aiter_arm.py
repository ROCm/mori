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
"""aiter's ``MegaMoEV2`` (aiter 408a2ebfd1 or later) as a benchmark arm, built as ATOM builds it: ``forward(max_tokens=
the EP-wide max rows)`` picks its small-input kernel up to 512 rows a rank and its large-input kernel above.

Shared experts: :class:`SharedIn` (DeepSeek V4.1 Flash's block-scaled FP8 shared expert, as aiter's op test builds it;
MiniMax M3's with 1x32 scales) and :class:`ProShared` (DeepSeek V4 Pro's, as ATOM's Expert runs it), each with its dense
chain; :func:`shared_layer` calls ``forward(shared_in=)``.
"""

from __future__ import annotations

import contextlib
import os

import torch
import torch.distributed as dist


def _ensure_shmem():
    """mori shmem for aiter's dispatch (its symmetric heap), once a process, on the WORLD group."""
    import mori.shmem as ms

    if getattr(_ensure_shmem, "done", False):
        return
    os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "64G")
    ms.shmem_torch_process_group_init(dist.group.WORLD.group_name)
    _ensure_shmem.done = True


class AiterLayer:
    """``self(x, topk_weights, topk_ids)``: one ``forward``. With more than one kernel route the call passes the
    EP-wide max row count (a gloo all-reduce on the host; inside a graph capture it is baked in, like ATOM's padded
    batch size), else ``m_max``."""

    def __init__(self, moe, m_max, sync_max):
        self.moe, self.m_max, self._sync_max = moe, m_max, sync_max

    def max_tokens(self, rows):
        if not self._sync_max:
            return self.m_max
        t = torch.tensor([rows], dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return int(t.item())

    def __call__(self, x, topk_weights, topk_ids):
        mt = self.max_tokens(int(x.shape[0]))
        return self.moe.forward(x.contiguous(), topk_weights.float().contiguous(),
                                topk_ids.to(torch.int32).contiguous(), max_tokens=mt)  # fmt: skip


def make_aiter_layer(*, rank, world, net, m_max, weights, combine_wire, device):
    """aiter's layer for ``net`` at ``m_max`` with ``combine_wire`` rows, on ``weights`` (unshuffled MX fp4 w1, w1
    scales, w2, w2 scales; rows of w1 [gate | up]), which it shuffles as its tests do.
    """
    from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    torch.cuda.set_device(device)
    _ensure_shmem()
    act = net["act"]
    if act == "swigluoai" and net["swiglu_alpha"] != 1.702:
        raise ValueError("aiter's swigluoai has alpha 1.702 baked in")
    w1, w1_scale, w2, w2_scale = weights
    epr = w1.shape[0]

    def scales(s, gate_up):
        return shuffle_scale_a16w4(
            s.view(torch.uint8).reshape(-1, s.shape[-1]), epr, gate_up
        ).contiguous()

    moe = MegaMoEV2(
        rank=rank, world_size=world, model_dim=net["hidden"], inter_dim=net["inter"], experts=net["experts"],
        topk=net["topk"], quant="a8w4", max_tok_per_rank=int(m_max), swiglu_limit=float(net["swiglu_limit"] or 0.0),
        act=act, combine_wire=combine_wire, device=device.index,
        w1=shuffle_weight_a16w4(w1.view(torch.uint8).contiguous(), 16, True).contiguous(), w1_scale=scales(w1_scale, True),
        w2=shuffle_weight_a16w4(w2.view(torch.uint8).contiguous(), 16, False).contiguous(),
        w2_scale=scales(w2_scale, False),
        **(dict(zip(("situ_beta", "situ_linear_beta"), net["situ_betas"])) if act == "situv2" else {}),
    )  # fmt: skip
    plan = moe._bundle_plan
    layer = AiterLayer(
        moe, int(m_max), len(plan.small_m_mtprs) + bool(plan.large_m) > 1
    )
    layer.dims = (net["hidden"], net["inter"], net["swiglu_limit"], act)
    if rank == 0:
        print(f"[aiter] m_max={m_max} wire={combine_wire} small_m={plan.small_m_mtprs} large_m={plan.large_m}",
              flush=True)  # fmt: skip
    torch.cuda.synchronize()
    return layer


class SharedIn:
    """A shared expert as aiter's op test builds it (op_tests/multigpu_tests/test_mega_moe_v2.py ``_shared_in_expert``):
    E4M3 ``[gate | up]`` and down weights in the (16, 16) preshuffle with 32x32-block E8M0 scales (MiniMax M3,
    ``act="swigluoai"``: 1x32). ``sets``: one weight set a chain layer (``select_layer``). ``self(x)`` -> aiter's
    ``SharedExpertInput`` with ``dense()``, the dense chain: gemm_a8w8_blockscale -> the activation (``act="fused"``:
    silu_and_mul_mxfp8, ATOM's Expert; ``"split"``: silu_and_mul then per_1x32_mx_quant) -> gemm_a8w8_blockscale.
    ``pre``: x's MXFP8 pair from :meth:`prep` (static buffers filled outside the timed region, as ATOM's FFN seam
    hands it over)."""

    def __init__(self, device, hidden, inter, limit, seed=5, copies=1, act="silu"):
        from aiter import dtypes
        from aiter.ops.shuffle import shuffle_weight

        self.hidden, self.inter, self.limit = hidden, inter, limit
        # MiniMax M3: 1x32 scales; the kernels read them block-major
        self.oai = act == "swigluoai"
        gen = torch.Generator(device=device).manual_seed(seed)
        #: (E4M3 [rows, cols] unshuffled, uint8 block scales) of gate_up and down
        self.raw = []

        def weight(rows, cols):
            w = (torch.randn((rows, cols), device=device, generator=gen) * 0.5).to(
                torch.float8_e4m3fn
            )
            lo, hi = (122, 126) if self.oai else (117, 122)
            shape = (rows if self.oai else rows // 32, cols // 32)
            scale = torch.randint(
                lo, hi, shape, device=device, generator=gen, dtype=torch.uint8
            )
            self.raw.append((w, scale))
            return shuffle_weight(w, (16, 16)).contiguous(), scale.view(dtypes.fp8_e8m0)

        base = (*weight(2 * inter, hidden), *weight(hidden, inter))
        self.sets = [base] + [tuple(t.clone() for t in base) for _ in range(copies - 1)]
        self._ks_of, self._ks = None, None
        self.layer = 0
        self.pairs = {}

    def select_layer(self, layer):
        self.layer = layer % len(self.sets)

    def _kscales(self):
        """The current set's scales as aiter's kernels read them, converted once a ``sets`` list."""
        if self._ks_of is not self.sets:
            self._ks_of, self._ks = self.sets, [(b, d) for _, b, _, d in self.sets]
            if self.oai:
                from aiter.ops.flydsl.kernels.mega_moe.weights import (
                    block_major_shared_scales as bm,
                )

                self._ks = [(bm(b), bm(d)) for b, d in self._ks]
        return self._ks[self.layer]

    def prep(self, x):
        """x's MXFP8 pair into this row count's static buffers."""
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
        import aiter
        from aiter import dtypes
        from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant
        from aiter.ops.flydsl.kernels.mega_moe.weights import SharedExpertInput
        from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale

        e8 = dtypes.fp8_e8m0
        gate_up, gate_up_scale, down, down_scale = self.sets[self.layer]
        k_gu_scale, k_dn_scale = self._kscales()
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

        def gemm(a, a_scale, w, w_scale):
            return gemm_a8w8_blockscale(
                a, w, a_scale.view(e8), w_scale, dtype=dtypes.bf16, isBpreshuffled=True
            )

        def dense():
            gu = gemm(x_fp8, x_scale, gate_up, gate_up_scale)
            if act == "fused" and not self.oai:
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
                if self.oai:
                    aiter.swiglu_and_mul(mid, gu)
                else:
                    aiter.silu_and_mul(mid, gu, self.limit)
                mid_fp8, mid_scale = per_1x32_mx_quant(mid, quant_mode="fp8")
            return gemm(mid_fp8, mid_scale, down, down_scale)

        s = SharedExpertInput(x_fp8=x_fp8, x_scale=x_scale.view(e8), gate_up=gate_up, gate_up_scale=k_gu_scale,
                              down=down, down_scale=k_dn_scale)  # fmt: skip
        s.dense = dense
        return s


class ProShared:
    """DeepSeek V4 Pro's dense shared expert as ATOM's Expert runs it: 128x128-block E8M0 FP8 weights in the (16, 16)
    preshuffle; per_1x128 E8M0 quant (column-major scales) -> gemm_a8w8_blockscale_bpreshuffle -> silu_and_mul(limit)
    -> per_1x128 quant -> gemm_a8w8_blockscale_bpreshuffle (BF16 out)."""

    def __init__(self, device, hidden, inter, limit, seed=5, copies=1):
        from aiter import dtypes
        from aiter.ops.shuffle import shuffle_weight

        self.hidden, self.inter, self.limit = hidden, inter, limit
        gen = torch.Generator(device=device).manual_seed(seed)
        #: (E4M3 [rows, cols] unshuffled, uint8 block scales) of gate_up and down
        self.raw = []

        def weight(rows, cols):
            w = (torch.randn((rows, cols), device=device, generator=gen) * 0.5).to(
                torch.float8_e4m3fn
            )
            scale = torch.randint(117, 122, (rows // 128, cols // 128), device=device, generator=gen,
                                  dtype=torch.uint8)  # fmt: skip
            self.raw.append((w, scale))
            return shuffle_weight(w, (16, 16)).contiguous(), scale.view(dtypes.fp8_e8m0)

        base = (*weight(2 * inter, hidden), *weight(hidden, inter))
        self.sets = [base] + [tuple(t.clone() for t in base) for _ in range(copies - 1)]
        self.layer = 0

    def select_layer(self, layer):
        self.layer = layer % len(self.sets)

    def __call__(self, x):
        from aiter import dtypes, silu_and_mul
        from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle as gemm
        from aiter.ops.quant import per_group_quant_hip

        gate_up, gate_up_scale, down, down_scale = self.sets[self.layer]

        def quant(t):
            return per_group_quant_hip(t, quant_dtype=dtypes.fp8, group_size=128, transpose_scale=True,
                                       scale_type=dtypes.fp8_e8m0)  # fmt: skip

        xq, xs = quant(x)
        mid = torch.empty(
            (int(x.shape[0]), self.inter), dtype=dtypes.bf16, device=x.device
        )
        silu_and_mul(mid, gemm(xq, gate_up, xs, gate_up_scale, dtypes.bf16), self.limit)
        aq, as_ = quant(mid)
        return gemm(aq, down, as_, down_scale, dtypes.bf16)


@contextlib.contextmanager
def _shared_in_kernels():
    """aiter computes ``shared_in`` in its kernels (AITER_MEGA_SHARED_IN=1) where a call takes it."""
    old = os.environ.get("AITER_MEGA_SHARED_IN")
    os.environ["AITER_MEGA_SHARED_IN"] = "1"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("AITER_MEGA_SHARED_IN", None)
        else:
            os.environ["AITER_MEGA_SHARED_IN"] = old


class AiterSharedLayer:
    """``base``'s instance with ``forward(shared_in=)``: aiter's kernels compute the shared expert where the call takes
    it, else the arm runs routed + its dense chain. The first eager call of each T checks the fused output against
    routed + dense bit for bit on every rank (``SHIN_CHECK``)."""

    def __init__(self, base, shared, rank):
        self.base, self.shared, self.rank, self.moe = base, shared, rank, base.moe
        self.checked = set()

    def select_layer(self, layer):
        self.shared.select_layer(layer)

    def __call__(self, x, topk_weights, topk_ids):
        rows = int(x.shape[0])
        x = x.contiguous()
        w = topk_weights.float().contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        mt = self.base.max_tokens(rows)
        take = self.moe.shared_in_violation(mt) is None
        if (
            not torch.cuda.is_current_stream_capturing()
            and rows
            and rows not in self.checked
        ):
            self.checked.add(rows)
            bad = 0
            if take:
                with _shared_in_kernels():
                    got = self.moe.forward(
                        x, w, ids, max_tokens=mt, shared_in=self.shared(x)
                    )[:rows].clone()
                ref = (
                    self.moe.forward(x, w, ids, max_tokens=mt)[:rows]
                    + self.shared(x).dense()
                )
                bad = int((got.view(torch.int16) != ref.view(torch.int16)).sum().item())
            t = torch.tensor([bad, int(take), 1], dtype=torch.int64)
            dist.all_reduce(t)
            if self.rank == 0:
                how = ("PASS" if int(t[0]) == 0 else "FAIL") if take else "routed+dense"
                print(f"[aiter] SHIN_CHECK T={rows} max_tokens={mt} in_kernel_ranks={int(t[1])}/{int(t[2])} "
                      f"bad_elements={int(t[0])} {how}", flush=True)  # fmt: skip
        if not take:
            routed = self.moe.forward(x, w, ids, max_tokens=mt)
            return routed[:rows] + self.shared(x).dense() if rows else routed
        with _shared_in_kernels():
            return self.moe.forward(x, w, ids, max_tokens=mt, shared_in=self.shared(x))


def shared_layer(layer, rank, copies, shared=None):
    """``layer``'s instance with ``forward(shared_in=)`` on ``shared`` if it is a :class:`SharedIn`, else on one of the
    layer's dims (aiter's test weights)."""
    if not isinstance(shared, SharedIn):
        hidden, inter, limit, act = layer.dims
        shared = SharedIn(layer.moe.dev, hidden, inter, limit, copies=copies, act=act)
    return AiterSharedLayer(layer, shared, rank)
