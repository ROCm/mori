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
"""The operand layouts the gfx1250 mxfp8 GEMM reads, built once at weight load.

The same permutations as aiter's ``shuffle_weight(w, layout=(16, 16))`` and
``shuffle_mxfp8fp4_scale``, so a weight prepared by either is accepted by both.
The activation and its scale are read as they are quantised: ``[M, K]`` e4m3 and
``[M, K/32]`` ue8m0, both row major.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .layout import SCALE_BLOCK_K

#: The weight preshuffle's tile: 16 rows by 16 bytes, two of them per 32 K.
_W_ROWS, _W_BYTES = 16, 16
#: The weight-scale tile: 32 rows by 4 K-blocks.
_S_ROWS, _S_BLOCKS = 32, 4
#: ue8m0 for 2**0: what the scale rows added for padding hold.
_E8M0_ONE = 0x7F


def preshuffle_weight(w: torch.Tensor) -> torch.Tensor:
    """``[N, K]`` e4m3 weight -> the layout the GEMM's B loads expect.

    Viewed as ``[N/16, 16, K/32, 2, 16]`` and permuted to ``[N/16, K/32, 2, 16,
    16]``: each 16-row slab is stored 512 bytes per 32 K. Returns ``[N, K]`` of
    the input's dtype.
    """
    if w.dim() != 2 or w.element_size() != 1:
        raise ValueError(
            f"expected a 2-D one-byte [N, K] weight, got {tuple(w.shape)} {w.dtype}"
        )
    n, k = w.shape
    if n % _W_ROWS or k % (2 * _W_BYTES):
        raise ValueError(
            f"[N, K]=[{n}, {k}] must be multiples of [{_W_ROWS}, {2 * _W_BYTES}]"
        )
    out = w.contiguous().view(n // _W_ROWS, _W_ROWS, k // (2 * _W_BYTES), 2, _W_BYTES)
    return out.permute(0, 2, 3, 1, 4).contiguous().view(n, k)


def preshuffle_w_scale(scale: torch.Tensor) -> torch.Tensor:
    """``[N, K/32]`` ue8m0 weight scale -> 32 x 4 tiles, tile-row major.

    Rows are padded to a multiple of 32 with the exponent of 1.0; the result has
    the padded row count. Accepts ``torch.uint8`` or ``torch.float8_e8m0fnu`` and
    returns the same dtype.
    """
    if scale.dim() != 2 or scale.element_size() != 1:
        raise ValueError(
            f"expected a 2-D one-byte [N, K/32] scale, got {tuple(scale.shape)}"
        )
    s = scale.contiguous().view(torch.uint8)
    if s.shape[1] % _S_BLOCKS:
        raise ValueError(
            f"K/{SCALE_BLOCK_K}={s.shape[1]} must be a multiple of {_S_BLOCKS}"
        )
    pad = (-s.shape[0]) % _S_ROWS
    if pad:
        s = F.pad(s, (0, 0, 0, pad), value=_E8M0_ONE)
    rows, cols = s.shape
    out = s.view(rows // _S_ROWS, _S_ROWS, cols // _S_BLOCKS, _S_BLOCKS)
    return out.permute(0, 2, 1, 3).contiguous().view(rows, cols).view(scale.dtype)
