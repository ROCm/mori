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
"""Torch references for GemmAllReduceDecodeOp's all-reduce and quant (no aiter).

- :func:`wire_bound`: how far ``y`` may be from the sum of the all-reduce's inputs, per
  element, on the plan's wire;
- :func:`mx_quant_mismatches`: the op's ``y_fp8`` / ``y_scale`` against aiter's MXFP8
  1x32 formula applied to the op's own ``y``.
"""

import torch

FP8 = torch.float8_e4m3fn


def _group_amax(t, g):
    """The max over each run of ``g`` elements of the last dim, broadcast back."""
    n = t.shape[-1]
    v = t.unflatten(-1, (n // g, g)).amax(-1, keepdim=True)
    return v.expand(*v.shape[:-1], g).flatten(-2)


def wire_bound(x, ar):
    """A bound on ``|y - sum_r x_r|`` per element, for the op's ``y`` from the
    all-reduce's inputs ``x [W, M, N]`` (the ranks' BF16 GEMM outputs) on the plan's
    wire ``ar`` ("oneshot", "twoshot" or "two_stage"), with ``sum_r x_r`` an fp32 sum in
    any order.

    From ar_quant.hip:
    - **11 bits** (the Lamport kernels): a pack of 8 travels as ``m * 2^(fl - 9)``, ``fl``
      the exponent of the pack's amax and ``|m| <= 1022``. Rounding and the clamp leave
      less than ``2^(fl - 8) <= 2^-8 * amax8``. The one-shot sends every rank's term so,
      the two-shot every term but the reducer's own (bounded here as all of them), then
      the reduced pack.
    - **12 bits** (the two-stage all-gather): a 32-group travels as ``m * 2^(e - 2)``, ``e``
      aiter's scale exponent: ``amax32 < 448 * 2^e`` keeps ``|m| < 1792`` (no clamp), and
      ``2^e <= 8/7 * 2^-8 * amax32``, so the error is at most ``2^(e - 3) < 2^-10 * amax32``.
    - **BF16 roundings** (the two-stage's stage-1 sum, every path's output): at most
      ``2^-8`` of the value.
    - **fp32 sums** (the op's and the reference's): under ``2^-21 * sum_r |x_r|``.

    Then 5% for taking the amaxes on the exact sum rather than the rounded one, and
    ``2^-120`` for the exponents' clamp at -127.
    """
    x = x.double()
    ax = x.abs()
    sa = x.sum(0).abs()
    step = 2.0**-8
    if ar == "two_stage":
        b = 2 * step * sa + 2.0**-10 * _group_amax(sa, 32)
    else:
        a8 = _group_amax(ax, 8).sum(0)
        b = step * (a8 + sa)
        if ar == "twoshot":
            b = b + step * (_group_amax(sa, 8) + step * a8)
        elif ar != "oneshot":
            raise ValueError(f"wire_bound: unknown all-reduce {ar!r}")
    return 1.05 * (b + 2.0**-21 * ax.sum(0)) + 2.0**-120


def mx_quant_1x32(y):
    """aiter's ``dynamic_mxfp8_quant`` of a BF16 ``[M, N]`` tensor by the formula
    ar_quant.hip follows:

        scale byte = clamp(floor(log2(bits(amax) + 0x200000 & 0xff800000)) - 8,
                           -127, 127) + 127
        fp8 = rne(x * 2^-u)

    as ``(fp8 bytes [M, N], x * 2^-u [M, N] in fp32, scale bytes [M, N/32])``. The
    rounded amax is a power of two, so its log2 is read off the exponent field; ``y`` is
    finite with ``|y| < 1.75 * 2^127``. Not the workers' ``quant_1x32``, which takes
    ``ceil(log2(amax / 448))``: at amax = 448 that is 0, aiter's is 1.
    """
    m, n = y.shape
    g = y.float().view(m, n // 32, 32)
    bits = g.abs().amax(dim=2).view(torch.int32)
    ab = (bits + 0x200000) & -0x800000  # & 0xff800000
    u = (((ab >> 23) & 0xFF) - 127 - 8).clamp(-127, 127)  # ab = 0: log2 -inf -> -127
    scaled = g * ((127 - u) << 23).view(torch.float32)[..., None]  # 2^-u, exactly
    q = scaled.to(FP8).view(torch.uint8)
    return q.view(m, n), scaled.view(m, n), (u + 127).to(torch.uint8)


def mx_quant_mismatches(y, y_fp8, y_scale):
    """The op's quant of its own ``y`` against :func:`mx_quant_1x32`:
    ``(bytes that differ, fp8 bytes on the other side of an exact tie)``.

    The second are not counted in the first. aiter's own test of this quant allows any
    fp8 byte one off for the fp32 -> fp8 cast's rounding; here only the far neighbour of
    a value exactly halfway between two fp8 values passes, and the count says whether
    the hardware breaks ties as torch does (to even).
    """
    q, scaled, s = mx_quant_1x32(y)
    got = y_fp8.view(torch.uint8)
    near = q.view(FP8).float()
    far = 2 * scaled - near  # the other neighbour, if scaled is a midpoint
    far_q = far.to(FP8)
    tie = (far != near) & (far_q.float() == far)
    flip = tie & (got == far_q.view(torch.uint8)) & (got != q)
    bad = int(((got != q) & ~flip).sum()) + int((y_scale.view(torch.uint8) != s).sum())
    return bad, int(flip.sum())
