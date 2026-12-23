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
"""The weight layout ``MegaMoeOp`` reads: MX fp4 weights and their e8m0 scales, preshuffled.

The same layout as aiter's ``shuffle_weight_a16w4`` / ``shuffle_scale_a16w4`` (the
``is_guinterleave`` path of ``aiter/ops/shuffle.py``), which MegaMoE's GEMMs read; copied
because mori does not depend on aiter. For gfx950 only.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

_N_LANE, _K_PACK = 16, 16  # shuffle_weight's ``layout``
#: the shared expert's weight formats (MegaMoeSharedWeights.fmt)
SHARED_FORMATS = ("mxfp8", "mxfp4", "bf16")


def _shuffle_weight(w: torch.Tensor, gate_up: bool) -> torch.Tensor:
    """``[E, N, K // 2]`` packed fp4 -> the 16-lane MFMA order, gate and up lanes interleaved."""
    E, N, K_pk = w.shape
    if gate_up:
        N //= 2
    k_lane = 64 // _N_LANE
    n0, k0 = N // _N_LANE, K_pk // (k_lane * _K_PACK)
    if gate_up:
        x = w.view(E, 2, n0, _N_LANE, k0, k_lane, _K_PACK).permute(0, 2, 1, 4, 5, 3, 6)
    else:
        x = w.view(E, n0, _N_LANE, k0, k_lane, _K_PACK).permute(0, 1, 3, 4, 2, 5)
    return x.contiguous().view(w.shape)


def _shuffle_scale(s: torch.Tensor, experts: int, gate_up: bool) -> torch.Tensor:
    """``[E * N, K // 32]`` e8m0 -> the scale order of the a16w4 MFMA (two 4-scale dwords per tile-K
    group; K // 32 is padded to a multiple of 8 with 1.0)."""
    rows, k = s.shape
    if k % 8:
        pad = torch.full(
            (rows, (k + 7) // 8 * 8), 0x7F, dtype=torch.uint8, device=s.device
        )
        pad[:, :k] = s
        s, k = pad, pad.shape[1]
    n = rows // experts
    k_pack, n_pack, n_lane = 2, 2, 16
    k_lane = 64 // n_lane
    k1, n1 = k // k_pack // k_lane, n // n_lane // n_pack
    if 32 * k * k_pack * k_lane < 256:
        raise ValueError("K must be at least 256")
    if gate_up:
        x = s.view(experts, n_pack, n1, n_lane, k1, k_pack, k_lane).permute(
            0, 2, 4, 6, 3, 5, 1
        )
    else:
        x = s.view(experts, n1, n_pack, n_lane, k1, k_pack, k_lane).permute(
            0, 1, 4, 6, 3, 5, 2
        )
    return x.contiguous().view(s.shape)


def _shuffle_fp8(w: torch.Tensor) -> torch.Tensor:
    """``[N, K]`` one byte an element -> aiter's ``shuffle_weight(w, (16, 16))``: 16-row x 32-byte tiles, each
    as two 16 x 16-byte halves."""
    n, k = w.shape
    return (
        w.view(n // 16, 16, k // 32, 2, 16)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(n, k)
    )


class MegaMoeSharedWeights(NamedTuple):
    """One layer's shared expert in the layout ``MegaMoeOp(shared_inter=...)`` reads, the same on every rank:
    E4M3 bytes in aiter's (16, 16) preshuffle (``shuffle_weight(w, (16, 16))``, as the dense MXFP8 GEMM reads
    them) and row-major E8M0 1x32 scales, all ``uint8``: ``w1`` ``[2 * shared_inter, hidden]`` (rows
    ``[gate | up]``), ``w1_scale`` ``[2 * shared_inter, hidden // 32]``, ``w2`` ``[hidden, shared_inter]``,
    ``w2_scale`` ``[hidden, shared_inter // 32]``. Build it with :func:`preshuffle_shared_weights`, or wrap
    tensors already in that layout with :meth:`from_preshuffled`. ``scale_block``: the scale grid the weights came
    with (1: 1x32, 32: 32x32 blocks, 128: 128x128 blocks), checked against the layout's dense format by the op.
    ``fmt``: "mxfp8", or "mxfp4" (MiniMax M3's MXFP4 checkpoint: two E2M1 values a byte, the lower K index in the low
    nibble, ``w1`` ``[2 * shared_inter, hidden // 2]``, ``w2`` ``[hidden, shared_inter // 2]``, the same 1x32 scales
    and preshuffle), found from the dtype or the shapes; "bf16" (Kimi K3): ``w1`` and ``w2``
    row-major ``torch.bfloat16``, no scales (None).
    """

    w1: torch.Tensor
    w1_scale: torch.Tensor | None
    w2: torch.Tensor
    w2_scale: torch.Tensor | None
    scale_block: int = 1
    fmt: str = "mxfp8"

    @classmethod
    def from_preshuffled(cls, w1, w1_scale, w2, w2_scale) -> "MegaMoeSharedWeights":
        """Wrap weights already in this layout (e.g. a framework's (16, 16)-preshuffled MXFP8 linears), checking
        the shapes only (32x32 / 128x128 block scales expanded to 1x32 rows)."""
        return _shared_checked(w1, w1_scale, w2, w2_scale)


def _block_scales(s: torch.Tensor, rows: int, cols: int) -> tuple[torch.Tensor, int]:
    """E8M0 ``s`` of a ``[rows, cols]`` weight as row-major 1x32 scales and its grid: 32x32 / 128x128 blocks
    repeated over their rows (and 1x32 groups); a 1x32 tensor as it is (grid 1)."""
    for b in (32, 128):
        if (
            s.dim() == 2
            and rows % b == 0
            and cols % b == 0
            and tuple(s.shape) == (rows // b, cols // b)
        ):
            return (
                s.repeat_interleave(b, 0).repeat_interleave(b // 32, 1).contiguous(),
                b,
            )
    return s, 1


def _is_fp4(w1, w1_scale) -> bool:
    """MXFP4 shared weights: an E2M1 dtype, or two values a byte against the 1x32 scales."""
    if w1.dtype == getattr(torch, "float4_e2m1fn_x2", None):
        return True
    return (
        w1.dim() == 2
        and w1_scale.dim() == 2
        and 2 * w1.shape[1] == 32 * w1_scale.shape[1]
    )


def _shared_checked(w1, w1_scale, w2, w2_scale) -> MegaMoeSharedWeights:
    """The four tensors as contiguous ``uint8`` views, shapes checked (see :class:`MegaMoeSharedWeights`); block
    scales expanded to 1x32 rows."""
    fp4 = _is_fp4(w1, w1_scale)
    t = [x.contiguous().view(torch.uint8) for x in (w1, w1_scale, w2, w2_scale)]
    if any(x.dim() != 2 for x in t):
        raise ValueError("shared expert weights and scales must be 2-D")
    b1 = b2 = 1
    if not fp4:
        t[1], b1 = _block_scales(t[1], *t[0].shape)
        t[3], b2 = _block_scales(t[3], *t[2].shape)
    if b1 != b2:
        raise ValueError(
            f"shared expert: w1_scale and w2_scale have different grids ({b1} / {b2})"
        )
    # values a byte; inter, hidden multiples of 32 values and of 32 bytes (the preshuffle's tile)
    vb = 2 if fp4 else 1
    n1, hidden = t[0].shape[0], t[0].shape[1] * vb
    inter = n1 // 2
    want = (
        (2 * inter, hidden // vb),
        (2 * inter, hidden // 32),
        (hidden, inter // vb),
        (hidden, inter // 32),
    )
    if (
        n1 % 32
        or hidden % (32 * vb)
        or inter % (32 * vb)
        or any(tuple(x.shape) != w for x, w in zip(t, want))
    ):
        el = " // 2" if fp4 else ""
        raise ValueError(
            f"shared expert ({SHARED_FORMATS[fp4]}): w1 [2 * inter, hidden{el}], w1_scale [2 * inter, hidden // 32], "
            f"w2 [hidden, inter{el}], w2_scale [hidden, inter // 32] (inter, hidden multiples of {32 * vb}), got "
            f"{[tuple(x.shape) for x in t]}"
        )
    return MegaMoeSharedWeights(*t, scale_block=b1, fmt=SHARED_FORMATS[fp4])


def _shared_bf16(w1, w2) -> MegaMoeSharedWeights:
    """BF16 ``w1`` ``[2 * inter, hidden]`` and ``w2`` ``[hidden, inter]`` as they are."""
    ok = (
        w1.dim() == w2.dim() == 2
        and w1.shape[0] == 2 * w2.shape[1]
        and w1.shape[1] == w2.shape[0]
    )
    if not ok or w2.dtype != torch.bfloat16:
        raise ValueError(
            f"shared expert (bf16): w1 [2 * inter, hidden] and w2 [hidden, inter] in bf16, got "
            f"{tuple(w1.shape)} {w1.dtype} and {tuple(w2.shape)} {w2.dtype}"
        )
    return MegaMoeSharedWeights(
        w1.contiguous(), None, w2.contiguous(), None, fmt="bf16"
    )


def preshuffle_shared_weights(ws1, ws1_scale, ws2, ws2_scale) -> MegaMoeSharedWeights:
    """The shared expert's checkpoint weights in the layout ``MegaMoeOp(shared_inter=...)`` reads.

    Inputs, row-major: ``ws1`` ``[2 * shared_inter, hidden]`` E4M3 (``torch.float8_e4m3fn`` or ``uint8``), rows
    ``[gate | up]``; ``ws1_scale`` ``[2 * shared_inter, hidden // 32]`` E8M0 (``torch.float8_e8m0fnu`` or
    ``uint8``), one per 32 values along K; ``ws2`` ``[hidden, shared_inter]`` and ``ws2_scale``
    ``[hidden, shared_inter // 32]``: the same. Block scales (DeepSeek V4: 32x32 ``[rows // 32, cols // 32]``,
    128x128 ``[rows // 128, cols // 128]``) are expanded to those. MXFP4 (MiniMax M3's other checkpoint): ``ws1``
    ``[2 * shared_inter, hidden // 2]`` and ``ws2`` ``[hidden, shared_inter // 2]`` (``torch.float4_e2m1fn_x2`` or
    ``uint8``, two values a byte, the lower K index in the low nibble), the same 1x32 scales. About 58 MB a layer at
    MiniMax M3's shape (MXFP4: 29 MB). Run it once, at load time.

    BF16 (Kimi K3): ``ws1`` and ``ws2`` ``torch.bfloat16``, both scales None; wrapped in place, no copy.
    """
    if ws1.dtype == torch.bfloat16:
        if ws1_scale is not None or ws2_scale is not None:
            raise ValueError("shared expert (bf16): no scales")
        return _shared_bf16(ws1, ws2)
    c = _shared_checked(ws1, ws1_scale, ws2, ws2_scale)
    return c._replace(w1=_shuffle_fp8(c.w1), w2=_shuffle_fp8(c.w2))


class MegaMoeWeights(NamedTuple):
    """One MoE layer's experts on this rank, in the layout ``MegaMoeOp`` reads: what
    :func:`preshuffle_weights` returns, or :meth:`from_aiter` wraps. The op accepts weights only in this
    type, so tensors that were never preshuffled (same byte count, wrong order) are not taken by mistake.
    ``shared``: the layer's shared expert (:class:`MegaMoeSharedWeights`), which an op built with
    ``shared_inter`` needs and a routed-only op ignores.
    """

    w1: torch.Tensor
    w1_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    shared: MegaMoeSharedWeights | None = None

    @classmethod
    def from_aiter(cls, w1, w1_scale, w2, w2_scale, *, shared=None) -> "MegaMoeWeights":
        """Wrap weights already shuffled for aiter's MegaMoE, without shuffling them again: aiter's
        ``shuffle_weight_a16w4`` / ``shuffle_scale_a16w4`` (the ``is_guinterleave`` path) as of aiter
        ``bc55ab2cc``, the commit ``_vendor`` copies. Checks the shapes: ``w1`` ``[E, 2 * inter, hidden // 2]``
        and ``w2`` ``[E, hidden, inter // 2]``, one byte per element (two fp4 values), and scales of
        ``E * 2 * inter * hidden // 32`` and ``E * hidden * inter // 32`` bytes."""
        if (
            w1.dim() != 3
            or w2.dim() != 3
            or w1.element_size() != 1
            or w2.element_size() != 1
        ):
            raise ValueError(
                "w1 and w2 must be [E, N, K // 2] with one byte per element, "
                f"got {tuple(w1.shape)} {w1.dtype} and {tuple(w2.shape)} {w2.dtype}"
            )
        E, n1, k1 = w1.shape
        inter, hidden = n1 // 2, 2 * k1
        if n1 % 2 or tuple(w2.shape) != (E, hidden, inter // 2):
            raise ValueError(
                f"w1 {tuple(w1.shape)} gives E={E}, inter={inter}, hidden={hidden}: "
                f"w2 must be {(E, hidden, inter // 2)}, got {tuple(w2.shape)}"
            )
        for name, t, nbytes in (
            ("w1_scale", w1_scale, E * n1 * hidden // 32),
            ("w2_scale", w2_scale, E * hidden * inter // 32),
        ):
            if t.numel() * t.element_size() != nbytes:
                raise ValueError(
                    f"{name} must hold {nbytes} bytes, got {t.numel() * t.element_size()}"
                )
        return cls(w1, w1_scale, w2, w2_scale, shared)


def preshuffle_weights(w1, w1_scale, w2, w2_scale, *, shared=None) -> MegaMoeWeights:
    """Return ``MegaMoeWeights(w1, w1_scale, w2, w2_scale)`` in the layout ``MegaMoeOp`` reads.

    Inputs, for this rank's ``E`` experts, row-major:

    * ``w1`` ``[E, 2 * inter, hidden // 2]``: MX fp4 (``torch.float4_e2m1fn_x2`` or ``uint8``, two
      values per byte, the lower K index in the low nibble), rows ``[gate | up]``;
    * ``w1_scale`` ``[E * 2 * inter, hidden // 32]`` (or ``[E, 2 * inter, hidden // 32]``): e8m0,
      one per 32 values along K;
    * ``w2`` ``[E, hidden, inter // 2]`` and ``w2_scale`` ``[E * hidden, inter // 32]``: the same.

    ``shared``: the layer's shared expert as :func:`preshuffle_shared_weights` returns it (for an op built with
    ``shared_inter``). Run it once, at load time.
    """
    w1 = w1.contiguous().view(torch.uint8)
    w2 = w2.contiguous().view(torch.uint8)
    E = w1.shape[0]
    s1 = w1_scale.contiguous().view(torch.uint8).reshape(-1, w1_scale.shape[-1])
    s2 = w2_scale.contiguous().view(torch.uint8).reshape(-1, w2_scale.shape[-1])
    return MegaMoeWeights(
        _shuffle_weight(w1, gate_up=True),
        _shuffle_scale(s1, E, gate_up=True),
        _shuffle_weight(w2, gate_up=False),
        _shuffle_scale(s2, E, gate_up=False),
        shared,
    )


__all__ = [
    "MegaMoeSharedWeights",
    "MegaMoeWeights",
    "preshuffle_shared_weights",
    "preshuffle_weights",
]
