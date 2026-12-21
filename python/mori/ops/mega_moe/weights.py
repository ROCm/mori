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

from typing import NamedTuple

import torch

_N_LANE, _K_PACK = 16, 16  # shuffle_weight's ``layout``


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


class MegaMoeWeights(NamedTuple):
    """One MoE layer's experts on this rank, in the layout ``MegaMoeOp`` reads: what
    :func:`preshuffle_weights` returns, or :meth:`from_aiter` wraps. The op accepts weights only in this
    type, so tensors that were never preshuffled (same byte count, wrong order) are not taken by mistake.
    """

    w1: torch.Tensor
    w1_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor

    @classmethod
    def from_aiter(cls, w1, w1_scale, w2, w2_scale) -> "MegaMoeWeights":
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
        return cls(w1, w1_scale, w2, w2_scale)


def preshuffle_weights(w1, w1_scale, w2, w2_scale) -> MegaMoeWeights:
    """Return ``MegaMoeWeights(w1, w1_scale, w2, w2_scale)`` in the layout ``MegaMoeOp`` reads.

    Inputs, for this rank's ``E`` experts, row-major:

    * ``w1`` ``[E, 2 * inter, hidden // 2]``: MX fp4 (``torch.float4_e2m1fn_x2`` or ``uint8``, two
      values per byte, the lower K index in the low nibble), rows ``[gate | up]``;
    * ``w1_scale`` ``[E * 2 * inter, hidden // 32]`` (or ``[E, 2 * inter, hidden // 32]``): e8m0,
      one per 32 values along K;
    * ``w2`` ``[E, hidden, inter // 2]`` and ``w2_scale`` ``[E * hidden, inter // 32]``: the same.

    Run it once, at load time.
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
    )


__all__ = ["MegaMoeWeights", "preshuffle_weights"]
