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
"""Compare --dump outputs of two arms bit for bit: mm_cmp_dump.py DIR base arm [arm ...]."""

import glob
import os
import sys

import torch

d, base, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
for arm in arms:
    n = same = 0
    bad = []
    for f in sorted(glob.glob(os.path.join(d, f"{base}_*.pt"))):
        g = os.path.join(d, arm + os.path.basename(f)[len(base) :])
        if not os.path.exists(g):
            continue
        a, b = torch.load(f, map_location="cpu"), torch.load(g, map_location="cpu")
        n += 1
        if a.shape == b.shape and torch.equal(
            a.view(torch.uint8) if a.dtype == torch.bfloat16 else a,
            b.view(torch.uint8) if b.dtype == torch.bfloat16 else b,
        ):
            same += 1
        else:
            bad.append(os.path.basename(g))
            if a.shape == b.shape:
                fa, fb = a.float(), b.float()
                nd = int((fa != fb).sum())
                rows = (
                    int((fa != fb).reshape(fa.shape[0], -1).any(1).sum())
                    if fa.dim() > 1
                    else nd
                )
                print(
                    f"  {os.path.basename(g)}: {nd} values in {rows} rows differ, max |d| {float((fa - fb).abs().max()):.4g},"
                    f" max |a| {float(fa.abs().max()):.4g}"
                )
    print(
        f"CMP {arm} vs {base}: {same}/{n} bit-identical"
        + ("" if not bad else f" DIFF {bad[:6]}")
    )
